//! Connected-component labelling for binary masks, and the pieces and enclosed holes of a mask.
//!
//! [`Connectivity::Face`] matches `scipy.ndimage.label(mask)` with its default structuring
//! element (connectivity 1, face neighbours only); [`Connectivity::Full`] matches niimath's
//! `-bwlabel 26` (face, edge and corner neighbours).
//!
//! [`mask_components`] describes a mask the way the masking stage's own steps see it: its
//! pieces as [`MaskOp::LargestComponent`](crate::pipeline::MaskOp::LargestComponent) counts them
//! (26-connected), and its holes as [`fill_holes`](crate::utils::fill_holes) and
//! [`MaskOp::Imfill`](crate::pipeline::MaskOp::Imfill) fill them (6-connected background not
//! reaching the edge of the grid, as MATLAB's `imfill(bw, 'holes')` on a 3D mask).
//!
//! Volumes are x-fastest: voxel `(x, y, z)` is at `x + nx·(y + ny·z)`.

use crate::error::{check_len, InputError};

/// Which neighbours of a voxel count as touching it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connectivity {
    /// The 6 face neighbours.
    Face,
    /// All 26 neighbours: faces, edges and corners.
    Full,
}

/// Label the connected foreground (non-zero) components of `mask`, on a grid of `dims` voxels.
///
/// Returns `(labels, sizes)`: `labels[i]` is 0 for background or a 1-based component id, and
/// `sizes[k]` is the voxel count of component `k` (`sizes[0]` is unused and always 0). Ids are
/// given in raster order of each component's first voxel.
///
/// # Errors
/// [`InputError`] if `mask` does not have `nx·ny·nz` voxels.
pub fn label_components(
    mask: &[u8],
    dims: (usize, usize, usize),
    connectivity: Connectivity,
) -> Result<(Vec<u32>, Vec<usize>), InputError> {
    check_len("connected-component labelling: mask", mask.len(), dims.0 * dims.1 * dims.2)?;
    Ok(label(mask, dims, connectivity))
}

/// [`label_components`] for a mask already known to match `dims`.
pub(crate) fn label(
    mask: &[u8],
    dims: (usize, usize, usize),
    connectivity: Connectivity,
) -> (Vec<u32>, Vec<usize>) {
    let (nx, ny, nz) = dims;
    let nxy = nx * ny;
    let mut label = vec![0u32; mask.len()];
    let mut sizes = vec![0usize]; // index 0 = background
    let mut stack = Vec::new();
    for seed in 0..mask.len() {
        if mask[seed] == 0 || label[seed] != 0 {
            continue;
        }
        let id = sizes.len() as u32;
        let mut size = 0;
        label[seed] = id;
        stack.push(seed);
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y, z) = (i % nx, (i / nx) % ny, i / nxy);
            let mut visit = |j: usize| {
                if mask[j] != 0 && label[j] == 0 {
                    label[j] = id;
                    stack.push(j);
                }
            };
            match connectivity {
                Connectivity::Face => {
                    if x > 0 { visit(i - 1); }
                    if x + 1 < nx { visit(i + 1); }
                    if y > 0 { visit(i - nx); }
                    if y + 1 < ny { visit(i + nx); }
                    if z > 0 { visit(i - nxy); }
                    if z + 1 < nz { visit(i + nxy); }
                }
                Connectivity::Full => {
                    for zz in z.saturating_sub(1)..(z + 2).min(nz) {
                        for yy in y.saturating_sub(1)..(y + 2).min(ny) {
                            for xx in x.saturating_sub(1)..(x + 2).min(nx) {
                                visit(xx + yy * nx + zz * nxy);
                            }
                        }
                    }
                }
            }
        }
        sizes.push(size);
    }
    (label, sizes)
}

/// Keep only the largest connected component of `mask`.
///
/// Mirrors lab2im's `get_largest_connected_component`: an all-background mask is returned
/// unchanged, and ties go to the component encountered first in the raster scan.
pub(crate) fn largest_component(
    mask: &[u8],
    dims: (usize, usize, usize),
    connectivity: Connectivity,
) -> Vec<u8> {
    let (label, sizes) = label(mask, dims, connectivity);
    if sizes.len() <= 1 {
        return mask.to_vec();
    }
    let mut best = 1usize;
    for (id, &size) in sizes.iter().enumerate().skip(2) {
        if size > sizes[best] {
            best = id;
        }
    }
    let best = best as u32;
    label.iter().map(|&l| (l == best) as u8).collect()
}

/// The 6-connected pieces of the background (zero voxels) of `mask`, labelled as [`label`] does
/// (`labels`, `sizes`), and for each piece whether it reaches the edge of the grid. A piece that
/// does not is a hole.
pub(crate) fn background_pieces(mask: &[u8], dims: (usize, usize, usize)) -> (Vec<u32>, Vec<usize>, Vec<bool>) {
    let (nx, ny, nz) = dims;
    let background: Vec<u8> = mask.iter().map(|&m| (m == 0) as u8).collect();
    let (labels, sizes) = label(&background, dims, Connectivity::Face);
    let mut reaches_edge = vec![false; sizes.len()];
    for (i, &l) in labels.iter().enumerate() {
        if l != 0 {
            let (x, y, z) = (i % nx, (i / nx) % ny, i / (nx * ny));
            if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
                reaches_edge[l as usize] = true;
            }
        }
    }
    (labels, sizes, reaches_edge)
}

/// The separate pieces of a mask and the holes it encloses; see [`mask_components`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskComponents {
    /// Voxels in each 26-connected piece of the mask, in raster order of each piece's first
    /// voxel. Its length is the number of pieces.
    pub pieces: Vec<usize>,
    /// Voxels in each hole: each 6-connected piece of the background that does not reach the
    /// edge of the grid, in raster order. Its length is the number of holes.
    pub holes: Vec<usize>,
}

/// The pieces of `mask` (non-zero voxels, 26-connected) and the holes it encloses (6-connected
/// background not touching the grid's edge), on a grid of `dims` voxels.
///
/// The connectivities are the masking stage's: pieces are what
/// [`MaskOp::LargestComponent`](crate::pipeline::MaskOp::LargestComponent) chooses between, and
/// holes are what [`fill_holes`](crate::utils::fill_holes) with no size limit, or
/// [`MaskOp::Imfill`](crate::pipeline::MaskOp::Imfill), fills.
///
/// # Errors
/// [`InputError`] if `mask` does not have `nx·ny·nz` voxels.
pub fn mask_components(mask: &[u8], dims: (usize, usize, usize)) -> Result<MaskComponents, InputError> {
    check_len("mask components: mask", mask.len(), dims.0 * dims.1 * dims.2)?;
    let (_, mut pieces) = label(mask, dims, Connectivity::Full);
    pieces.remove(0);
    let (_, sizes, reaches_edge) = background_pieces(mask, dims);
    let holes = sizes.iter().zip(&reaches_edge).skip(1).filter(|(_, &edge)| !edge).map(|(&n, _)| n).collect();
    Ok(MaskComponents { pieces, holes })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn largest_component_keeps_only_the_biggest_blob() {
        let dims = (6, 1, 1);
        // two components: {0,1,2} and {4}
        let mask = [1u8, 1, 1, 0, 1, 0];
        assert_eq!(largest_component(&mask, dims, Connectivity::Face), vec![1, 1, 1, 0, 0, 0]);
    }

    #[test]
    fn diagonal_neighbours_are_separate_components() {
        // 6-connectivity: (0,0,0) and (1,1,0) touch only at a corner.
        let dims = (2, 2, 1);
        let mut mask = vec![0u8; 4];
        mask[0] = 1; // (0,0,0)
        mask[3] = 1; // (1,1,0)
        let (_, sizes) = label(&mask, dims, Connectivity::Face);
        assert_eq!(sizes.len() - 1, 2, "expected two separate components");
    }

    #[test]
    fn full_connectivity_joins_corner_neighbours() {
        // (0,0,0) and (1,1,1) touch only at a corner: one component under 26-connectivity.
        let dims = (2, 2, 2);
        let mut mask = vec![0u8; 8];
        mask[0] = 1;
        mask[7] = 1;
        let (_, sizes) = label_components(&mask, dims, Connectivity::Full).unwrap();
        assert_eq!(sizes, vec![0, 2]);
        let (_, sizes) = label_components(&mask, dims, Connectivity::Face).unwrap();
        assert_eq!(sizes, vec![0, 1, 1]);
    }

    #[test]
    fn background_pieces_find_a_hole_and_the_outside() {
        // A line of three zeros inside a 5³ block of ones, and the block's surrounding zeros.
        let n = 7;
        let mut mask = vec![0u8; n * n * n];
        for z in 1..6 { for y in 1..6 { for x in 1..6 { mask[x + n * (y + n * z)] = 1; } } }
        for x in 2..5 { mask[x + n * (3 + n * 3)] = 0; }
        let (labels, sizes, reaches_edge) = background_pieces(&mask, (n, n, n));
        let hole = labels[2 + n * (3 + n * 3)] as usize;
        assert_eq!((sizes[hole], reaches_edge[hole]), (3, false));
        assert!(reaches_edge[labels[0] as usize]);
        assert_eq!(sizes.len(), 3);
    }

    #[test]
    fn empty_mask_is_returned_unchanged() {
        let mask = vec![0u8; 8];
        assert_eq!(largest_component(&mask, (2, 2, 2), Connectivity::Full), mask);
    }

    #[test]
    fn labelling_refuses_a_mask_not_matching_the_grid() {
        let e = label_components(&[1u8; 7], (2, 2, 2), Connectivity::Face).unwrap_err();
        assert_eq!(e.to_string(), "connected-component labelling: mask has 7 values, expected 8");
    }

    #[test]
    fn mask_components_counts_pieces_and_enclosed_holes() {
        // A 5×5×5 cube with its centre out, one voxel apart in a corner, and a notch cut into
        // the cube's face from outside, which is open to the background and so not a hole.
        let dims = (9, 9, 9);
        let at = |x: usize, y: usize, z: usize| x + 9 * y + 81 * z;
        let mut mask = vec![0u8; 729];
        for z in 1..6 { for y in 1..6 { for x in 1..6 { mask[at(x, y, z)] = 1; } } }
        mask[at(3, 3, 3)] = 0;
        mask[at(1, 3, 3)] = 0;
        mask[at(8, 8, 8)] = 1;
        let c = mask_components(&mask, dims).unwrap();
        assert_eq!(c, MaskComponents { pieces: vec![123, 1], holes: vec![1] });
    }

    #[test]
    fn a_background_region_touching_the_grid_edge_is_not_a_hole() {
        // A 3×3×1 ring: its centre is enclosed in-plane but lies on the grid's z edge.
        let mut mask = vec![1u8; 9];
        mask[4] = 0;
        assert_eq!(mask_components(&mask, (3, 3, 1)).unwrap().holes, Vec::<usize>::new());
    }

    #[test]
    fn mask_components_refuses_a_mask_not_matching_the_grid() {
        let e = mask_components(&[0u8; 9], (2, 2, 2)).unwrap_err();
        assert_eq!(e.to_string(), "mask components: mask has 9 values, expected 8");
    }
}
