# Animation direction

Use Chapter 01, KerrMetric in blackhole/scenes.py, as the local reference for
new scenes. The user likes the visual economy and continuous mathematical
storytelling in [3Blue1Brown's videos](https://github.com/3b1b/videos).
This repo uses Manim Community. Keep the established opening intact when
extending a chapter. Give each new chapter its own scene, as in PenroseProcess.

## What belongs on screen

- Start directly with the mathematical object. The opening is Einstein's
  equation alone. Bring in the three assumptions one at a time as mathematics.
  Leave out title cards, boxes, underbraces, underlines and narration captions.
- Let a few words do a specific job. A local phrase such as “Time dilation”
  or a character's question is enough. Avoid paragraphs, definition panels
  and a running commentary above or below the equation.
- Use Computer Modern through MathTex and Tex. Use black for algebra, dark
  slate for spatial scenes and the palette in blackhole/theme.py. Time is
  gold, radial terms pale blue and angular terms teal. Use coral for the
  coupling in the energy argument. Keep the Kerr mixed term white on reveal,
  with no pulse, enlargement or special highlight.

## How equations should move

- The user's reference for a “fancy transform” was the ordinary Manim
  Transform between two numbers. Interpolate the actual shapes on straight
  paths. Avoid clockwise or counterclockwise arcs, decorative effects and
  fading one whole equation out to write its successor.
- Morph the vacuum equation directly into Schwarzschild. Visit all four
  terms from left to right, including ds². Turn just that term into a short
  phrase in its own space, hold, then turn it back. Keep all other symbols,
  operators and baselines still. Avoid detours defining r_s or dΩ².
- Preserve continuity between algebra and geometry. The metric itself wraps
  into the black hole. On the return, use the sphere AND the grid as the
  source of the two-line Kerr equation. Let the spin develop, then resolve
  the geometry into glyphs quickly. See geometry_to_metric in scenes.py.
- Do substitutions where the symbols live. For a static observer change dr,
  dθ and both instances of dφ to zero in place. Keep dt. Collapse each
  affected term and close the gap immediately. Match the surrounding zero
  size, operator spacing and baseline. Skip the extra conditions line.
- Expand r_s, then Σ, then substitute G = c = 1 directly without a units
  heading. Show the timelike inequality, isolate the expression of interest
  and solve one algebraic step at a time. Put the horizon definition beside
  the final static limit on the same line. Avoid an extra blue formula above.
- Reserve r_s = 2GM/c² for the Schwarzschild length, including where it
  abbreviates the mass coefficient in Kerr. Use r_+ for the rotating outer
  horizon throughout. In geometrized units r_+ = M + √(M² − a²).
  These radii coincide only at zero spin. The outer static limit depends on θ.

## Black holes and Psi

- Every horizon is a completely black, smooth silhouette. Avoid specular
  highlights, gradients, blur, glow, outlines and a gold ring at the throat.
  Keep the warped grid below the xy-plane and the axes fixed during spin.
  Twist the inner grid faster than the outside. A brief curved arrow can
  introduce the rotation. Keep individual grid lines readable.
- Keep Psi recognizable as a lowercase ψ with soft blue curves, white eyes
  and arms formed by the symbol. Use gaze, blinks and small tilts to direct
  attention. Reserve a mouth for a specific expression.
- Distinguish the two questions. The first Psi peeks in from the lower left
  and asks “What happens when a black hole rotates?” in a hand-drawn speech
  bubble. Keep that moment. For “Which case is true?” place the words once
  above the bottom-center Psi as it looks left, then right. Go straight to
  two matched 3D views. Skip the growing thought cloud, panel outlines,
  floating question marks and overhead diagrams for this comparison.
- In the comparison the left Psi goes around the hole. The right Psi holds
  perfectly still while the grid turns. Avoid straining, wobbling, drifting
  or adding unexplained ticks beside the character. In the reveal, use one
  3D view with a translucent teal ergosphere. Show the inner Psi being
  carried along while the outer Psi stays fixed. End with both visible.

## Timing and review

- Use duration() and the existing TIME_SCALE of 1.5. Adjust individual
  beats locally. Give an idea time to register, keep transitions brisk
  and leave the final result long enough to read. Do not globally retime
  the chapter for a change to one shot.
- Keep scene choreography in scenes.py, reusable geometry in objects.py
  and character artwork in creatures.py. Remove obsolete transition code
  when replacing an effect.
- Preview from the repository root, substituting the relevant scene name.

      nix develop -c manim -pql --fps 30 blackhole/scenes.py KerrMetric

- Inspect the motion and holds at preview size. Check for jumping symbols,
  leftover glyphs, stray strokes, camera jumps, clipping and occlusion.
  Check the last frame of an orbit. Verify 30 fps and decode the full MP4.
