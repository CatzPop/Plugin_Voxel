//! Whether the ground of a place is made, for whoever waits before somebody
//! goes there (`engine_backend`'s `AreaReadyRegistration`).
//!
//! Physics makes a terrain's colliders around bodies only, from the bricks the
//! world's queries keep ([`crate::solids`]), and holds a body until they are
//! there. A place nobody is at yet has no such bricks, so asking for it here
//! has them made: the first body to arrive finds its ground.
//!
//! The answer is about the ground within `REACH` of the place. It leaves out
//! what lies further away, how the ground looks, the rocks of asteroid fields
//! and what fell off a terrain. A place high above the ground is ready, and a
//! body that falls from it is held near the ground as any other is.

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use engine_backend::scene::level_streaming::sources::StreamingSource;
use glam::DVec3;
use helio_voxel_world::Planet;
use helio_voxel_world::queries::{BrickKey, QUERY_BRICK, WorldQueries, region};
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};
use pulsar_solids::Region;

use crate::VoxelTerrainComponent;
use crate::runtime::VoxelTerrainRuntime;
use crate::solids::coming;

/// Metres around a place in which its ground is made. Physics asks for the
/// blocks up to about 3 m around a character that stands there; the rest is
/// [`SLACK`].
const REACH: f64 = 4.0;

/// Metres a place may be from one that was looked at and count as the same.
const SLACK: f64 = 1.0;

/// How long the ground of a place may take. Physics lets a body go on without
/// its ground after the same time.
const LONGEST: Duration = Duration::from_secs(30);

/// Places one terrain remembers. A guess at more than are waited for at once:
/// one that was forgotten only has its bricks listed again.
const REMEMBERED: usize = 16;

/// The places of one terrain that were asked for, the oldest first.
#[derive(Default)]
pub(crate) struct Areas(Mutex<Vec<Area>>);

/// A place and what of its ground is still to be made.
struct Area {
    /// The recipe of the world it was looked at in: another one has other
    /// ground.
    recipe: u64,
    /// In the world, metres.
    place: DVec3,
    /// In the terrain's own frame, metres.
    local: DVec3,
    /// When it was first asked for.
    since: Instant,
    /// The bricks that are not made yet.
    missing: Vec<BrickKey>,
}

impl Area {
    fn new(planet: &Planet, place: DVec3, local: DVec3) -> Self {
        // The surface in a brick takes cells of the bricks beside it: two
        // bricks further hold all of those, across a brick's diagonal too.
        let brick = f64::from(QUERY_BRICK) * planet.grid().voxel_size();
        let mut bricks = region(planet, local, REACH + 2.0 * brick);
        // It leaves out what is over all ground, which the highest surface
        // borders on.
        let above = |key: &BrickKey| BrickKey {
            k: key.k + 1,
            ..*key
        };
        let above: Vec<BrickKey> = bricks.iter().map(above).collect();
        bricks.extend(above);
        Self {
            recipe: planet.recipe_fingerprint(),
            place,
            local,
            since: Instant::now(),
            missing: bricks.into_iter().collect(),
        }
    }
}

impl Areas {
    /// Whether the ground of `planet` around `place` is made, which is at
    /// `local` in its frame. What is not made is asked for. The bricks of a
    /// place are listed once, which locates some thousand points on the grid;
    /// asking again allocates nothing.
    fn is_made(&self, queries: &WorldQueries, planet: &Planet, place: DVec3, local: DVec3) -> bool {
        let recipe = planet.recipe_fingerprint();
        // The queries take over another world a few milliseconds after it is
        // shown, and drop the bricks of the one before.
        if queries.planet().recipe_fingerprint() != recipe {
            return false;
        }
        let mut areas = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        areas.retain(|area| area.recipe == recipe);
        // Ground may pass under the same place faster than it is made. What was
        // asked for there first is finished, or it would never be ready.
        let known = areas.iter().position(|area| {
            area.local.distance(local) <= SLACK || area.place == place && !area.missing.is_empty()
        });
        let index = known.unwrap_or_else(|| {
            if areas.len() == REMEMBERED {
                areas.remove(0);
            }
            areas.push(Area::new(planet, place, local));
            areas.len() - 1
        });
        let area = &mut areas[index];
        if area.missing.is_empty() {
            return true;
        }
        queries.want_missing(&mut area.missing);
        if !area.missing.is_empty() && area.since.elapsed() >= LONGEST {
            tracing::warn!(
                "the ground at {place} is not made after {LONGEST:?}: nobody waits for it any more"
            );
            area.missing.clear();
        }
        area.missing.is_empty()
    }
}

/// Whether every terrain has made the ground around `source`
/// (`AreaReadyRegistration::is_ready`). It is where no terrain is.
pub fn is_ready(world: &World, source: &StreamingSource) -> bool {
    let place = DVec3::from_array(source.position);
    let terrains = world.query::<&VoxelTerrainComponent>();
    // Every terrain is asked, also after one that is not ready, so that they
    // make their ground at the same time.
    terrains.fold(true, |ready, (entity, terrain)| {
        is_ground_ready(world, entity, terrain, place) && ready
    })
}

fn is_ground_ready(
    world: &World,
    entity: Entity,
    terrain: &VoxelTerrainComponent,
    place: DVec3,
) -> bool {
    if !terrain.enabled || !attachments::is_enabled(world, entity) {
        return true;
    }
    // A terrain that cannot be placed is nowhere, and says so itself.
    let Ok((at, _)) = crate::world::owner_transform(world, entity) else {
        return true;
    };
    let Some(runtime) = VoxelTerrainRuntime::of(world, entity) else {
        // Its runtime comes with the scene's next step, unless nothing
        // generates it.
        return !crate::world::is_generated(terrain) || !may_come(world, entity, terrain, place);
    };
    let (Some(planet), Some(queries)) = (runtime.world(), runtime.queries()) else {
        // A world that does not build never comes.
        return runtime.has_failed() || !may_come(world, entity, terrain, place);
    };
    let local = at.to_local(place);
    if planet.grid().radial(local) > planet.outer_radius() + REACH {
        return true;
    }
    runtime.areas().is_made(queries, &planet, place, local)
}

/// Whether a terrain without a world may have ground around `place` once it is
/// built.
fn may_come(world: &World, entity: Entity, terrain: &VoxelTerrainComponent, place: DVec3) -> bool {
    coming(world, entity, terrain).meets(&Region::around(place, DVec3::splat(REACH)))
}
