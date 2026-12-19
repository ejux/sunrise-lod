use super::commands_common::Target;
use mod_api::LivingRef;

impl crate::game::ClientGame<'_> {
    pub(in crate::game) fn client_living_read_target(
        &self,
        lp: &crate::game::ClientTurn,
        living: LivingRef,
    ) -> Option<Target> {
        match self.native_client_entity_target(lp, living.entity())? {
            Target::Player => Some(Target::Player),
            _ => None,
        }
    }

    pub(in crate::game) fn client_living_target_alive(&self, _id: u32) -> bool {
        false
    }

    pub(in crate::game) fn client_living_absorption(
        &self,
        lp: &crate::game::ClientTurn,
        living: LivingRef,
    ) -> Option<f32> {
        let Target::Player = self.client_living_read_target(lp, living)? else {
            return None;
        };
        Some(lp.common.pl.player.as_ref()?.health.absorption())
    }

    pub(in crate::game) fn client_living_attribute_value(
        &self,
        lp: &crate::game::ClientTurn,
        living: LivingRef,
        id: &str,
    ) -> Option<f64> {
        let Target::Player = self.client_living_read_target(lp, living)? else {
            return None;
        };
        let player = lp.common.pl.player.as_ref()?;
        let key = player.attributes.key(id)?;
        player
            .attributes
            .value(Some(key), sunrise_world::attribute_map::ValueKind::Computed)
            .ok()
    }

    pub(in crate::game) fn client_living_equipment_stack<'a>(
        &self,
        lp: &'a crate::game::ClientTurn,
        living: LivingRef,
        slot: mod_api::EquipmentSlot,
    ) -> Option<sunrise_sim::mobs::finalize::EquipmentRead<'a>> {
        use mod_api::EquipmentSlot;
        let Target::Player = self.client_living_read_target(lp, living)? else {
            return None;
        };
        let stack = match slot {
            EquipmentSlot::MainHand => lp.common.pl.inventory.get(lp.common.pl.selected)?.as_ref(),
            EquipmentSlot::OffHand => lp.common.pl.offhand.as_ref(),
            EquipmentSlot::Head => lp.common.pl.armor[0].as_ref(),
            EquipmentSlot::Chest => lp.common.pl.armor[1].as_ref(),
            EquipmentSlot::Legs => lp.common.pl.armor[2].as_ref(),
            EquipmentSlot::Feet => lp.common.pl.armor[3].as_ref(),
            EquipmentSlot::Body | EquipmentSlot::Saddle => {
                lp.common.pl.equipment.get(slot as usize)
            }
        }?;
        Some(sunrise_sim::mobs::finalize::EquipmentRead::resident(stack))
    }

    pub(in crate::game) fn client_living_use_ticks(
        &self,
        lp: &crate::game::ClientTurn,
        living: LivingRef,
    ) -> Option<Option<u32>> {
        let Target::Player = self.client_living_read_target(lp, living)? else {
            return None;
        };
        Some(lp.common.pl.using.map(|(_, ticks)| ticks))
    }

    pub(in crate::game) fn client_living_used_item_hand(
        &self,
        lp: &crate::game::ClientTurn,
        living: LivingRef,
    ) -> Option<mod_api::Hand> {
        let Target::Player = self.client_living_read_target(lp, living)? else {
            return None;
        };
        self.common.used_hand(&lp.common)
    }

    pub(in crate::game) fn client_item_combat_actor(
        &self,
        lp: &crate::game::ClientTurn,
        actor: LivingRef,
    ) -> Option<(bool, bool, f64, bool)> {
        let Target::Player = self.client_living_read_target(lp, actor)? else {
            return None;
        };
        let p = lp.common.pl.player.as_ref()?;
        Some((true, lp.common.pl.creative, p.fall_distance, p.fall_flying))
    }
}
