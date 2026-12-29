# Bone Per Vertex Limit

Takes the smallest weights off vertices which have **too many bones**, and shares them between the bones which are left.

- It works on the selected vertices, or on every visible skin when none are selected.
- Every other weight tool keeps to the limit as well.
- Locked weights are never taken off, so some vertices can stay over it.
