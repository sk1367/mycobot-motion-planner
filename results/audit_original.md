| Pose  | x, y, z (mm)           | Distance from base axis (mm) | Reachable | In keep-out | Verdict                                          |
|-------|------------------------|------------------------------|-----------|-------------|--------------------------------------------------|
| HOME  | 0, 0, 0                | 0                            | no        | yes         | fail: unreachable, inside the base keep-out zone |
| PICK  | -158.2, -101.77, 12.39 | 188                          | yes       | no          | pass                                             |
| POS_A | -30, -10, 30           | 32                           | yes       | yes         | fail: inside the base keep-out zone              |
| POS_B | 30, -10, 30            | 32                           | yes       | yes         | fail: inside the base keep-out zone              |
