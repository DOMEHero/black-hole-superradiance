# Chapter 03 sources

The opening pairs the first pages of Yakov Zel'dovich's two papers. He predicted
that electromagnetic waves reflected from a rotating conducting cylinder
could gain energy at the expense of the cylinder's rotation.

- [Generation of Waves by a Rotating Body](http://jetpletters.ru/ps/1604/article_24607.pdf),
  *JETP Letters* **14**, 180 (1971). The article begins partway down the page.
- [Amplification of Cylindrical Electromagnetic Waves Reflected from a Rotating Body](https://jetp.ras.ru/cgi-bin/dn/e_035_06_1085.pdf),
  *Soviet Physics JETP* **35**, 1085 (1972).

Each PNG is the complete first page of the English edition, rendered with
`pdftoppm -f 1 -l 1 -singlefile -scale-to 2000 -png`. Manim adds the title
highlights during playback.

[Stephen Hawking](https://commons.wikimedia.org/wiki/File:Stephen_Hawking.StarChild_%28cropped%29.jpg)
is a public-domain NASA StarChild photograph in the crop published on Wikimedia
Commons. Chapter 03 traces the uploaded `hawking.jpg` directly. The outline
builds over 1.8 seconds, with the photograph filling in during the last 30%.
The portrait then moves left to make space for the area theorem.

The portrait and standalone `TracePsi` demo share the edge tracing and delayed
fill in [3Blue1Brown's TracePicture](https://github.com/3b1b/videos/blob/master/_2016/brachistochrone/drawing_images.py#L101-L157).
Each uses a fixed shuffle seed so repeated renders draw the same edges in the
same order. Run the demo with
`nix develop -c manim -pql --fps 30 blackhole/trace_picture.py TracePsi`.

The derivation uses the [classical area theorem and first law](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/theoretical-physics/msc/current/black-holes/black-holes_aimet_notes.pdf#page=75)
for an uncharged Kerr black hole in geometrized units. It assumes a regular
future event horizon and the null energy condition. The argument multiplies
by a nonnegative factor and never divides by the surface gravity.

## Scalar wave scattering

The two wave shots show a single numerical experiment, paused for the
derivation. The displayed incident field is the large-radius form of one
positive-frequency mode. Its radial phase has a minus sign, so its crests
move inward at fixed azimuth. The spatial plot superposes 61 such modes
with a Gaussian envelope to make the direction of travel visible.

The solver in [waves.py](../../blackhole/waves.py) integrates the spin-zero
radial equation with an ingoing horizon boundary condition. It uses
\(G=c=M=1\), \(a=0.995\), \(\ell=m=1\) and \(0.18\leq\omega\leq0.45\).
The frame shows the equatorial slice of \(r\,\mathrm{Re}\,\Phi\) in
ingoing Kerr–Schild coordinates. Multiplying by \(r\) compensates for
geometric spreading. The camera looks down from 25° above the equator.
The wave surface meets the enlarged black silhouette at the horizon.
The transmitted part crosses the future horizon, while the outgoing
wave arises from scattering in the exterior. Both shots use the same
field scale, with blue for incidence and gold for reflection.

Chapter 1's curved grid sits below the equatorial plane. Its inner lines
turn faster to illustrate frame dragging. The grid and the wave share
the same clock across the pause for the derivation. The grid is a visual
aid and does not enter the radial equation.

The flux argument applies to each frequency separately. With outward
positive, the currents are \(T^r{}_\phi\) and \(-T^r{}_t\). Reversing both
signs for changes of the hole preserves the factor \(m/\omega\). Every
sample is below \(m\Omega_H\). The solver checks the reflected excess
against the negative horizon energy flux for each sample.

For this packet, the integrated energy gain is approximately **0.332%**.
To recover it, average the individual reflection gains with weights
\(\omega^2 |I_\omega|^2 \int_{-1}^{1}|S_\omega(x)|^2\,dx\), where
\(x=\cos\theta\), \(I_\omega\) is the incident Gaussian amplitude and
\(S_\omega(0)=1\) at the equator. The gain depends on the spin and spectrum.

See Brito, Cardoso and Pani, [Superradiance](https://arxiv.org/pdf/1501.06570),
sections 4.2 and 4.7 and Appendix C, for the first-law argument, Kerr
radial equation, asymptotic solutions and energy and angular momentum currents.
