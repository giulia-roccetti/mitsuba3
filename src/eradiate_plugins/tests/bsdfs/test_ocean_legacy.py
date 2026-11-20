import drjit as dr
import mitsuba as mi
import pytest

_bsdf_dict = {
    "type": "ocean_legacy",
    "component": 0,
    "wavelength": 1500,
    "wind_speed": 1.0,
    "wind_direction": 90.,
    "chlorinity": 19,
    "pigmentation": 0.3,
    "shadowing": False,
}


@pytest.mark.slow
def test_chi2_oceanic(variants_vec_backends_once_rgb):
    """
    Test the consistency of the oceanic BSDF using the chi2 test.
    """
    sample_func, pdf_func = mi.chi2.BSDFAdapter("ocean_legacy", {**_bsdf_dict, "shadowing": True})

    chi2 = mi.chi2.ChiSquareTest(
        domain=mi.chi2.SphericalDomain(),
        sample_func=sample_func,
        pdf_func=pdf_func,
        sample_dim=3,
        ires=16,
        res=201,
    )

    assert chi2.run()


def test_create_oceanic(variants_vec_backends_once_rgb):
    # Test constructor of oceanic BSDF
    brdf = mi.load_dict(_bsdf_dict)
    diff, gloss, comb = brdf.flags(0), brdf.flags(1), brdf.flags()

    # Obtain binary Mitsuba flags
    diff_flag = mi.BSDFFlags.DiffuseReflection | mi.BSDFFlags.FrontSide
    gloss_flag = mi.BSDFFlags.GlossyReflection | mi.BSDFFlags.FrontSide
    comb_flag = diff_flag | gloss_flag

    assert isinstance(brdf, mi.BSDF)
    assert diff == diff_flag
    assert gloss == gloss_flag
    assert comb == comb_flag


def test_traverse_oceanic(variants_vec_backends_once_rgb):
    # 6SV reference :
    # wavelenth 1500, windspeed 1
    ref_1500_1 = [
        1.91408132e-03,
        -5.44804487e-08,
        -5.45187861e-08,
        -5.45187861e-08,
        -5.45187861e-08,
    ]
    # wavelenth 550, windspeed 30
    ref2_550_30 = [0.11300096, 0.10733355, 0.10722339, 0.1055309, 0.11909937]

    def sph_to_eucl(theta, phi):
        """angles in radians, return Vector3f"""
        x = dr.sin(theta) * dr.cos(phi)
        y = dr.sin(theta) * dr.sin(phi)
        z = dr.cos(theta)
        return mi.Vector3f(x, y, z)

    vza = mi.Float(0.0, 22.475, 44.95, 67.425, 89.9)
    vaa = 0.0
    sza = 22.475
    saa = 0.0

    wi = sph_to_eucl(dr.deg2rad(vza), dr.deg2rad(vaa))
    wo = sph_to_eucl(dr.deg2rad(sza), dr.deg2rad(saa))
    n = dr.zeros(mi.Vector3f, dr.width(wi))
    n.z = 1.0
    si = dr.zeros(mi.SurfaceInteraction3f, dr.width(wi))
    si.wi = wi
    si.n = n

    ctx = mi.BSDFContext(mi.TransportMode.Radiance)

    brdf = mi.load_dict(_bsdf_dict)

    brdf_dr = brdf.eval(ctx, si, wo)
    brdf_np = brdf_dr.numpy()[0, :]
    assert dr.allclose(brdf_np * dr.pi, ref_1500_1, 0.001, 0.0001)

    params = mi.traverse(brdf)

    params["wavelength"] = 550.0
    params["wind_speed"] = 30.0
    params.update()

    brdf_dr = brdf.eval(ctx, si, wo)
    brdf_np = brdf_dr.numpy()[0, :]
    assert dr.allclose(brdf_np*dr.pi, ref2_550_30, 0.001, 0.0001)


def _wind_bitmap(a, b):
    """A 2-texel map: u < 0.5 -> a, u >= 0.5 -> b."""
    import numpy as np
    return {"type": "bitmap", "raw": True, "filter_type": "nearest",
            "data": mi.TensorXf(np.array([a, b], dtype=np.float32).reshape(1, 2, 1))}


def test_wind_map(variants_vec_backends_once_rgb):
    """Wind maps: at each texel, eval and pdf = the plugin with that texel's scalar wind (speeds on tabulated ones)."""
    import numpy as np
    th = np.radians([0.0, 20.0, 50.0, 75.0])
    ph = np.radians([0.0, 60.0, 170.0, 290.0])
    t, p = [x.ravel() for x in np.meshgrid(th, ph, indexing="ij")]
    d = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    i, o = [x.ravel() for x in np.meshgrid(np.arange(len(d)), np.arange(len(d)), indexing="ij")]
    n = len(i)
    ctx = mi.BSDFContext()
    wo = mi.Vector3f(*[mi.Float(d[o, k]) for k in range(3)])
    for comp in (0, 1, 2, 3):
        for u, speed, direction in ((0.25, 4.01, 30.0), (0.75, 12.01, 250.0)):
            si = dr.zeros(mi.SurfaceInteraction3f, n)
            si.wi = mi.Vector3f(*[mi.Float(d[i, k]) for k in range(3)])
            si.uv = mi.Point2f(u, 0.5)
            res = []
            for wind in ({"wind_speed": _wind_bitmap(4.01, 12.01), "wind_direction": _wind_bitmap(30.0, 250.0),
                          "wind_speed_max": 14.0},
                         {"wind_speed": speed, "wind_direction": direction}):
                b = mi.load_dict({**_bsdf_dict, "shadowing": True, "component": comp, "wavelength": 550.0, **wind})
                res.append((np.array(b.eval(ctx, si, wo)), np.array(b.pdf(ctx, si, wo))))
            (e_map, p_map), (e_sc, p_sc) = res
            assert np.allclose(e_map, e_sc, rtol=1e-5, atol=1e-7 * np.abs(e_sc).max())
            assert np.allclose(p_map, p_sc, rtol=1e-5, atol=1e-7 * np.abs(p_sc).max())


@pytest.mark.slow
def test_chi2_wind_map(variants_vec_backends_once_rgb):
    """sample() follows pdf() with a wind map (at a texel of each wind)."""
    for u in (0.25, 0.75):
        def bsdf_dict():
            return {**_bsdf_dict, "shadowing": True, "wavelength": 550.0, "wind_speed": _wind_bitmap(3.0, 12.0),
                    "wind_direction": _wind_bitmap(30.0, 250.0), "wind_speed_max": 14.0}
        b = mi.load_dict(bsdf_dict())
        ctx = mi.BSDFContext()
        wi = mi.Vector3f(0.5, 0.0, 0.8660254)

        def si_of(n):
            si = dr.zeros(mi.SurfaceInteraction3f, n)
            si.wi = wi
            si.uv = mi.Point2f(u, 0.5)
            return si

        def sample(s):
            bs, w = b.sample(ctx, si_of(dr.width(s)), s[0], mi.Vector2f(s[1], s[2]))
            return bs.wo, dr.select(dr.all(w == 0), 0.0, 1.0)

        chi2 = mi.chi2.ChiSquareTest(domain=mi.chi2.SphericalDomain(), sample_func=sample,
                                     pdf_func=lambda wo: b.pdf(ctx, si_of(dr.width(wo)), wo),
                                     sample_dim=3, ires=16, res=201)
        assert chi2.run()
