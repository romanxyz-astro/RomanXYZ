import copy
import pickle

from romanxyz.grism.trace import OpticalModelTrace


def test_copy_shares_model_caches():
    """for_frame / copy.copy must keep the loaded model and compiled functions (reloading them per frame cost ~4x
    in extract2d); pickling must still drop them."""

    tm = OpticalModelTrace()
    tm._funcs[1], tm._model["m"] = "compiled", "model"
    cp = copy.copy(tm)
    assert cp._funcs is tm._funcs and cp._model is tm._model
    cp.wave_range = (0.75, 2.2)
    assert tm.wave_range != cp.wave_range
    restored = pickle.loads(pickle.dumps(tm))
    assert restored._funcs == {} and restored._model == {}
