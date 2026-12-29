# Optimise Skin

Moves each bone, measures **how far the vertices go with it**, and takes off the weights which make next to no difference.

- With a threshold of 0.01, a bone loses its weight on a vertex which moves less than 0.01 when the bone moves by 1.
- What is taken off is shared between the bones which are left.
- Every skin layer counts when measuring, but only the **active layer** is changed.
- It works on the selected vertices, or on every visible skin when none are selected.
