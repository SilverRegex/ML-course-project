# Path representation oracle diagnostic

Per-path label-informed oracle approximation only; no learned basis, predictor, score improvement or novelty evidence

| Split | Clock | Controls (including zero anchor) | Targets | Rows | Oracle coordinate RMSE (yards) |
|---|---|---:|---:|---:|---:|
| training | physical_time | 6 | 40981 | 498849 | 0.01517261 |
| training | physical_time | 10 | 40981 | 498849 | 0.00657035 |
| training | physical_time | 16 | 40981 | 498849 | 0.00431468 |
| training | arrival_progress | 6 | 40981 | 498849 | 0.00674080 |
| training | arrival_progress | 10 | 40981 | 498849 | 0.00329202 |
| training | arrival_progress | 16 | 40981 | 498849 | 0.00201893 |
| validation | physical_time | 6 | 5038 | 62758 | 0.01381906 |
| validation | physical_time | 10 | 5038 | 62758 | 0.00448186 |
| validation | physical_time | 16 | 5038 | 62758 | 0.00302742 |
| validation | arrival_progress | 6 | 5038 | 62758 | 0.00505705 |
| validation | arrival_progress | 10 | 5038 | 62758 | 0.00221457 |
| validation | arrival_progress | 16 | 5038 | 62758 | 0.00118738 |

Fixed48 splines use only a prefix of knots on shorter requests; arrival-scaled splines use the full basis. Same K can have different effective rank and local resolution. Oracle floor does not establish generalization.

The JSON includes week/horizon/turn slices, row and trajectory tails, effective ranks, exact key counts and hashes. No configuration is selected.

Raw-versus-stored maximum displacement difference: 7.32421875682e-06 yards.
Completed in 51.36 seconds using CPU only, four torch threads and one OpenBLAS thread.
