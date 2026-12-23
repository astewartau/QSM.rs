//! Mesh utilities for BET

/// Build neighbor matrix for vectorized neighbor lookups
///
/// Returns (neighbor_matrix, neighbor_counts) where:
/// - neighbor_matrix[i] contains the indices of vertex i's neighbors (padded with usize::MAX)
/// - neighbor_counts[i] is the number of valid neighbors for vertex i
pub fn build_neighbor_matrix(n_vertices: usize, faces: &[[usize; 3]], max_neighbors: usize) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut neighbor_lists: Vec<Vec<usize>> = vec![Vec::new(); n_vertices];

    for &[v0, v1, v2] in faces {
        // Add edges v0-v1, v1-v2, v2-v0
        for &(a, b) in &[(v0, v1), (v1, v2), (v2, v0)] {
            if !neighbor_lists[a].contains(&b) {
                neighbor_lists[a].push(b);
            }
            if !neighbor_lists[b].contains(&a) {
                neighbor_lists[b].push(a);
            }
        }
    }

    // Find actual max neighbors
    let actual_max = neighbor_lists.iter().map(|n| n.len()).max().unwrap_or(0);
    let padded_max = actual_max.max(max_neighbors);

    // Build padded matrix
    let mut neighbor_matrix: Vec<Vec<usize>> = Vec::with_capacity(n_vertices);
    let mut neighbor_counts: Vec<usize> = Vec::with_capacity(n_vertices);

    for neighs in neighbor_lists {
        neighbor_counts.push(neighs.len());
        let mut row = neighs;
        row.resize(padded_max, usize::MAX);
        neighbor_matrix.push(row);
    }

    (neighbor_matrix, neighbor_counts)
}

/// bet2's `Mpoint::local_normal`: the sum of its triangles' `Triangle::normal()`,
/// `(v2 − v0) × (v1 − v0)` (not normalised, so area-weighted), normalised.
pub fn bet2_vertex_normals(vertices: &[[f64; 3]], faces: &[[usize; 3]]) -> Vec<[f64; 3]> {
    let mut normals: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0]; vertices.len()];
    for &[i0, i1, i2] in faces {
        let (v0, v1, v2) = (vertices[i0], vertices[i1], vertices[i2]);
        let a = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let b = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        for &idx in &[i0, i1, i2] {
            for c in 0..3 {
                normals[idx][c] += n[c];
            }
        }
    }
    for n in normals.iter_mut() {
        let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if norm > 0.0 {
            for c in n.iter_mut() {
                *c /= norm;
            }
        }
    }
    normals
}

/// bet2's `Mpoint::medium_distance_of_neighbours` averaged over the vertices: the mean over
/// vertices of the mean distance to their neighbours. bet2 uses it as `l` in the surface
/// evolution (`bet2.cpp`, `step_of_computation`) and as `ml` in `Mesh::self_intersection`.
pub fn mean_neighbour_distance(vs: &[[f64; 3]], neighbor_matrix: &[Vec<usize>], neighbor_counts: &[usize]) -> f64 {
    let mut total = 0.0;
    for i in 0..vs.len() {
        let mut li = 0.0;
        for j in 0..neighbor_counts[i] {
            let q = vs[neighbor_matrix[i][j]];
            li += ((q[0] - vs[i][0]).powi(2) + (q[1] - vs[i][1]).powi(2) + (q[2] - vs[i][2]).powi(2)).sqrt();
        }
        total += li / neighbor_counts[i] as f64;
    }
    total / vs.len() as f64
}

/// bet2's `Mesh::self_intersection` (Bostrix/FSL-BET2 d5acd7f, `meshclass/mesh.cpp:940-975`):
/// how far the evolved surface has folded onto itself, compared with the starting sphere.
/// `bet2.cpp:808-849` reruns the evolution with stronger smoothing while this is over 4000.
///
/// `ml` and `mlo` are [`mean_neighbour_distance`] of the current and the original mesh. For
/// every ordered pair of vertices `(i, j)`, `j ≠ i` and `j` not a neighbour of `i` (bet2's
/// `operator<` on `Mpoint`: `j`'s position equals a neighbour's within 1e-8 per axis), that is
/// now closer than `ml`, it adds `(|i − j| / ml − |i₀ − j₀| / mlo)²`. Like bet2 it visits all
/// pairs, so each unordered pair counts twice, in bet2's order; 2562 vertices (the default
/// mesh) make 6.6 M distance checks per pass.
///
/// Vertices are in mm.
pub fn self_intersection_heuristic(
    current_vertices: &[[f64; 3]],
    original_vertices: &[[f64; 3]],
    neighbor_matrix: &[Vec<usize>],
    neighbor_counts: &[usize],
) -> f64 {
    if current_vertices.len() != original_vertices.len() {
        return f64::MAX;
    }

    let n = current_vertices.len();
    let ml = mean_neighbour_distance(current_vertices, neighbor_matrix, neighbor_counts);
    let mlo = mean_neighbour_distance(original_vertices, neighbor_matrix, neighbor_counts);

    if ml < 1e-10 || mlo < 1e-10 {
        return f64::MAX;
    }

    let ml_sq = ml * ml;
    let mut intersection = 0.0;
    for i in 0..n {
        let p = current_vertices[i];
        let po = original_vertices[i];
        for j in 0..n {
            if j == i {
                continue;
            }
            let q = current_vertices[j];
            let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] >= ml_sq {
                continue;
            }
            let adjacent = neighbor_matrix[i][..neighbor_counts[i]].iter().any(|&k| {
                let a = current_vertices[k];
                (a[0] - q[0]).abs() < 1e-8 && (a[1] - q[1]).abs() < 1e-8 && (a[2] - q[2]).abs() < 1e-8
            });
            if adjacent {
                continue;
            }
            let qo = original_vertices[j];
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / ml;
            let disto = ((po[0] - qo[0]).powi(2) + (po[1] - qo[1]).powi(2) + (po[2] - qo[2]).powi(2)).sqrt() / mlo;
            intersection += (dist - disto) * (dist - disto);
        }
    }

    intersection
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bet::icosphere::bet2_icosa;

    #[test]
    fn test_neighbor_matrix() {
        let (vertices, faces) = bet2_icosa(2);
        let (neighbor_matrix, neighbor_counts) = build_neighbor_matrix(vertices.len(), &faces, 6);

        assert_eq!(neighbor_matrix.len(), vertices.len());
        assert_eq!(neighbor_counts.len(), vertices.len());

        // Each vertex should have at least 1 neighbor
        for &count in &neighbor_counts {
            assert!(count >= 1);
        }
    }

    #[test]
    fn test_vertex_normals() {
        let (vertices, faces) = bet2_icosa(2);
        let normals = bet2_vertex_normals(&vertices, &faces);

        assert_eq!(normals.len(), vertices.len());

        // Normals should be unit length and point outward (same direction as vertex)
        for (v, n) in vertices.iter().zip(normals.iter()) {
            let norm = (n[0].powi(2) + n[1].powi(2) + n[2].powi(2)).sqrt();
            assert!((norm - 1.0).abs() < 1e-6, "Normal not unit length");

            // Dot product with vertex should be positive (outward pointing)
            let dot = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
            assert!(dot > 0.9, "Normal not pointing outward");
        }
    }

    #[test]
    fn test_neighbor_matrix_symmetry() {
        // Neighbor relationships must be symmetric: if A neighbors B then B neighbors A
        let (vertices, faces) = bet2_icosa(3);
        let n = vertices.len();
        let (neighbor_matrix, neighbor_counts) = build_neighbor_matrix(n, &faces, 6);

        for i in 0..n {
            for j in 0..neighbor_counts[i] {
                let ni = neighbor_matrix[i][j];
                // ni should have i in its neighbor list
                let found = (0..neighbor_counts[ni]).any(|k| neighbor_matrix[ni][k] == i);
                assert!(found, "Asymmetric neighbors: {} -> {} but not reverse", i, ni);
            }
        }
    }

    #[test]
    fn test_neighbor_matrix_single_triangle() {
        // Minimal mesh: one triangle with 3 vertices
        let faces = vec![[0, 1, 2]];
        let (neighbor_matrix, neighbor_counts) = build_neighbor_matrix(3, &faces, 6);

        assert_eq!(neighbor_counts.len(), 3);
        // Each vertex in a single triangle should have exactly 2 neighbors
        for &count in &neighbor_counts {
            assert_eq!(count, 2);
        }

        // Padding should be usize::MAX
        for row in &neighbor_matrix {
            for &val in row.iter().skip(2) {
                assert_eq!(val, usize::MAX);
            }
        }
    }

    #[test]
    fn test_neighbor_matrix_max_neighbors_padding() {
        // When max_neighbors > actual neighbors, rows should be padded
        let faces = vec![[0, 1, 2]];
        let (neighbor_matrix, _neighbor_counts) = build_neighbor_matrix(3, &faces, 10);

        // Each row should have at least 10 entries (max_neighbors)
        for row in &neighbor_matrix {
            assert!(row.len() >= 10);
        }
    }


    #[test]
    fn mean_neighbour_distance_averages_each_vertex_mean_over_vertices() {
        // Right triangle with legs 1: vertex 0 sees 1 and 1, vertices 1 and 2 see 1 and sqrt(2).
        let vertices: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (nm, nc) = build_neighbor_matrix(3, &[[0, 1, 2]], 6);
        let expected = (1.0 + 2.0 * (1.0 + 2.0_f64.sqrt()) / 2.0) / 3.0;
        assert!((mean_neighbour_distance(&vertices, &nm, &nc) - expected).abs() < 1e-12);
    }

    #[test]
    fn test_vertex_normals_degenerate_face() {
        // Include a degenerate triangle (zero area) alongside a valid one
        let vertices: Vec<[f64; 3]> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 0.0], // collinear with v0 and v1
        ];
        let faces = vec![
            [0, 1, 2],  // valid triangle
            [0, 1, 3],  // degenerate (collinear points)
        ];

        let normals = bet2_vertex_normals(&vertices, &faces);
        assert_eq!(normals.len(), 4);
        // The valid triangle's normal contribution should still produce finite normals
        for n in &normals {
            assert!(n[0].is_finite() && n[1].is_finite() && n[2].is_finite());
        }
    }

    #[test]
    fn test_vertex_normals_icosphere_subdivision_2() {
        // Higher subdivision level
        let (vertices, faces) = bet2_icosa(3);
        let normals = bet2_vertex_normals(&vertices, &faces);

        assert_eq!(normals.len(), vertices.len());
        for (v, n) in vertices.iter().zip(normals.iter()) {
            let norm = (n[0].powi(2) + n[1].powi(2) + n[2].powi(2)).sqrt();
            assert!((norm - 1.0).abs() < 1e-6, "Normal not unit length: {}", norm);

            let dot = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
            assert!(dot > 0.9, "Normal not pointing outward, dot={}", dot);
        }
    }

    #[test]
    fn test_self_intersection_heuristic_no_intersection() {
        // An icosphere that hasn't changed should have very low score
        let (vertices, faces) = bet2_icosa(2);
        let (nm, nc) = build_neighbor_matrix(vertices.len(), &faces, 6);
        let radius = 5.0;
        let scaled: Vec<[f64; 3]> = vertices
            .iter()
            .map(|v| [v[0] * radius, v[1] * radius, v[2] * radius])
            .collect();

        let score = self_intersection_heuristic(&scaled, &scaled, &nm, &nc);
        // Identical meshes should yield 0 (no differences)
        assert!((score - 0.0).abs() < 1e-6, "Expected ~0, got {}", score);
    }

    #[test]
    fn test_self_intersection_heuristic_expanded_mesh() {
        // Slightly expand the mesh uniformly -- should not indicate self-intersection
        let (vertices, faces) = bet2_icosa(2);
        let (nm, nc) = build_neighbor_matrix(vertices.len(), &faces, 6);
        let radius = 5.0;
        let original: Vec<[f64; 3]> = vertices
            .iter()
            .map(|v| [v[0] * radius, v[1] * radius, v[2] * radius])
            .collect();

        let expanded: Vec<[f64; 3]> = vertices
            .iter()
            .map(|v| [v[0] * radius * 1.1, v[1] * radius * 1.1, v[2] * radius * 1.1])
            .collect();

        let score = self_intersection_heuristic(&expanded, &original, &nm, &nc);
        assert!(score.is_finite(), "Score should be finite, got {}", score);
        // Uniform expansion should have a very low score (no folding)
        assert!(score < 4000.0, "Uniform expansion should not trigger self-intersection, score={}", score);
    }

    #[test]
    fn test_self_intersection_heuristic_mismatched_vertices() {
        let (nm, nc) = build_neighbor_matrix(3, &[[0, 1, 2]], 6);
        let v1: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let v2: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]; // wrong size

        let score = self_intersection_heuristic(&v1, &v2, &nm, &nc);
        assert_eq!(score, f64::MAX);
    }

    #[test]
    fn test_self_intersection_heuristic_collapsed_mesh() {
        // Collapse all vertices to the center -- extreme folding
        let (vertices, faces) = bet2_icosa(2);
        let (nm, nc) = build_neighbor_matrix(vertices.len(), &faces, 6);
        let radius = 5.0;
        let original: Vec<[f64; 3]> = vertices
            .iter()
            .map(|v| [v[0] * radius, v[1] * radius, v[2] * radius])
            .collect();

        // Collapse to a single point
        let collapsed: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0]; vertices.len()];

        let score = self_intersection_heuristic(&collapsed, &original, &nm, &nc);
        // All vertices at same point means ml ~ 0, which should give MAX
        assert_eq!(score, f64::MAX, "Collapsed mesh should have MAX score");
    }

    #[test]
    fn self_intersection_skips_neighbours_as_bet2_does() {
        // In a single triangle every pair is adjacent, so however it is squashed bet2 adds nothing.
        let original: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let squashed: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.05, 0.1, 0.0]];
        let (nm, nc) = build_neighbor_matrix(3, &[[0, 1, 2]], 6);
        assert_eq!(self_intersection_heuristic(&squashed, &original, &nm, &nc), 0.0);
    }

    #[test]
    fn self_intersection_counts_every_ordered_pair_of_non_neighbours() {
        // Two equal triangles 10 mm apart, brought to 0.1 mm apart: ml = mlo. Pairs closer than
        // ml: (0,3), (1,4), (2,5) at 0.1 (10 before) and (0,4), (1,3), (0,5), (2,3) at
        // sqrt(1.01) (sqrt(101) before); bet2 visits each in both orders.
        let tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let shifted = |dz: f64| -> Vec<[f64; 3]> {
            tri.iter().copied().chain(tri.iter().map(|p| [p[0], p[1], p[2] + dz])).collect()
        };
        let (nm, nc) = build_neighbor_matrix(6, &[[0, 1, 2], [3, 4, 5]], 6);
        let ml = (2.0 + 2.0_f64.sqrt()) / 3.0;
        let term = |d: f64, d0: f64| (d / ml - d0 / ml).powi(2);
        let expected = 2.0 * (3.0 * term(0.1, 10.0) + 4.0 * term(1.01_f64.sqrt(), 101.0_f64.sqrt()));
        let score = self_intersection_heuristic(&shifted(0.1), &shifted(10.0), &nm, &nc);
        assert!((score - expected).abs() < 1e-9 * expected, "score {score}, expected {expected}");
    }
}
