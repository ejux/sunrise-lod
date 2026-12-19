//! Hidden crafting recipe knowledge for /recipe, without recipe-book displays.
use crate::game::side_ops::player::PlayerSideGameExt as _;

pub trait ModCraftingCommandsGameExt1<'__sg>: crate::game::SideGame<'__sg> {
    fn change_mod_crafting_recipes(
        &mut self,
        lp: &mut crate::game::Turn<Self::TurnSide>,
        give: bool,
        ids: &[String],
    ) -> (Vec<String>, i32) {
        let (custom, ordinary): (Vec<_>, Vec<_>) = ids.iter().cloned().partition(|id| {
            matches!(
                crate::game::tables::GameItems::recipes(self).recipe(id),
                Some(sunrise_sim::crafting::Recipe::Mod(_))
            )
        });
        let mut count = 0;
        for id in custom {
            let changed = if give {
                self.recipe_book_mut(lp).recipes.insert(id)
            } else {
                self.recipe_book_mut(lp).recipes.remove(&id)
            };
            count += i32::from(changed);
        }
        (ordinary, count)
    }
}
impl<'__sg, G: crate::game::SideGame<'__sg>> ModCraftingCommandsGameExt1<'__sg> for G {}
