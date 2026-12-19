use super::*;

/// The unsliced search primitive. Compiled terrain graphs wrap this in a Y=0
/// slice through `compile_surface_search`, so their upper bound is horizontal.
#[derive(Clone, Debug)]
pub struct FindTopSurfaceSampler {
    density: Arc<dyn DensitySampler>,
    upper_bound: Arc<dyn DensitySampler>,
    lower_bound: i32,
    cell_height: i32,
    /// Not vanilla (far-terrain previews): return the zero crossing inside the found cell.
    refine: bool,
}
impl FindTopSurfaceSampler {
    pub fn new(
        density: Arc<dyn DensitySampler>,
        upper_bound: Arc<dyn DensitySampler>,
        lower_bound: i32,
        cell_height: i32,
    ) -> Result<Self, SampleError> {
        if cell_height <= 0 {
            return Err(DensityError::NonpositiveSteps.into());
        }
        Ok(Self {
            density,
            upper_bound,
            lower_bound,
            cell_height,
            refine: false,
        })
    }
    /// Not vanilla, for far-terrain previews: the search returns where the density crosses zero
    /// between the found lattice point and the one above it (linear, as vanilla's 8-block cell
    /// interpolation is in Y), so a final-density search gives the real surface to about a
    /// block. Starting at or below the surface returns the start lattice point.
    pub fn refined(mut self) -> Self {
        self.refine = true;
        self
    }
    fn refined_surface_from(
        &self,
        context: &mut SamplerContext,
        x: i32,
        z: i32,
        upper: f32,
    ) -> Result<f32, SampleError> {
        let floor = ((upper / self.cell_height as f32) as f64).floor() as i32;
        let mut y = floor.wrapping_mul(self.cell_height);
        let mut above: Option<f32> = None;
        while y > self.lower_bound {
            let d = self.density.sample_value(context, [x, y, z])?;
            if d > 0.0 {
                return Ok(match above {
                    Some(a) => y as f32 + self.cell_height as f32 * d / (d - a),
                    None => y as f32,
                });
            }
            above = Some(d);
            y = y
                .checked_sub(self.cell_height)
                .ok_or(SampleError::SurfaceSearchOverflow)?;
        }
        Ok(self.lower_bound as f32)
    }
    fn find_surface_from(
        &self,
        context: &mut SamplerContext,
        x: i32,
        z: i32,
        upper: f32,
    ) -> Result<i32, SampleError> {
        let quotient = upper / self.cell_height as f32;
        // Java 26.3 Mth.floor(float) widens to double, calls Math.floor,
        // then uses a saturating double-to-int conversion (NaN becomes zero).
        let floor = (quotient as f64).floor() as i32;
        let mut y = floor.wrapping_mul(self.cell_height);
        if y <= self.lower_bound {
            return Ok(self.lower_bound);
        }
        while y >= self.lower_bound {
            if self.density.sample_value(context, [x, y, z])? > 0.0 {
                return Ok(y);
            }
            // Malformed manually constructed bounds can otherwise wrap and
            // loop forever; serialized vanilla terrain bounds do not reach this.
            y = y
                .checked_sub(self.cell_height)
                .ok_or(SampleError::SurfaceSearchOverflow)?;
        }
        Ok(self.lower_bound)
    }
}
impl DensitySampler for FindTopSurfaceSampler {
    fn export(&self, e: &mut export::Exporter) -> Option<u32> {
        let upper = e.child(&self.upper_bound)?;
        let start = e.next_id();
        let density = e.with_free_y(self.cell_height, |e| e.child(&self.density))?;
        // ds_far_gen.csh searches with run_dep, which cannot run a FINDTOP inside the search.
        let nested = (start..e.next_id())
            .any(|n| e.nodes[n as usize * export::NODE_WORDS] & 255 == export::op::FINDTOP);
        if nested {
            return e.fail::<Self>();
        }
        Some(e.push(
            export::op::FINDTOP,
            [density, upper, self.lower_bound as u32, self.cell_height as u32, start, u32::from(self.refine)],
            &[density, upper],
            false,
        ))
    }
    fn sample_value(
        &self,
        context: &mut SamplerContext,
        [x, y, z]: [i32; 3],
    ) -> Result<f32, SampleError> {
        let upper = self.upper_bound.sample_value(context, [x, y, z])?;
        if self.refine {
            return self.refined_surface_from(context, x, z, upper);
        }
        Ok(self.find_surface_from(context, x, z, upper)? as f32)
    }
    fn sample_volume(
        &self,
        context: &mut SamplerContext,
        output: &mut [f32],
        volume: DensityVolume,
    ) -> Result<(), SampleError> {
        check_buffer(output, volume)?;
        if volume.sizes()[1] != 1 {
            return Err(SampleError::SurfaceRequiresSingleLayer);
        }
        self.upper_bound.sample_volume(context, output, volume)?;
        visit(volume, |index, [x, _, z]| {
            output[index] = if self.refine {
                self.refined_surface_from(context, x, z, output[index])?
            } else {
                self.find_surface_from(context, x, z, output[index])? as f32
            };
            Ok(())
        })
    }
}

pub fn compile_surface_search(
    density: Arc<dyn DensitySampler>,
    upper_bound: Arc<dyn DensitySampler>,
    lower_bound: i32,
    cell_height: i32,
) -> Result<SliceSampler, SampleError> {
    Ok(SliceSampler {
        input: Arc::new(FindTopSurfaceSampler::new(
            density,
            upper_bound,
            lower_bound,
            cell_height,
        )?),
        axes: SliceAxes::Y(0),
    })
}
