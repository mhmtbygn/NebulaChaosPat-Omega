import pathlib, sys
import numpy as np
import pytest
from spectral_solver import NITE
from finite_response import step_tensor_response, alignment_response


def test_exact_tensor_derivative():
    sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
    from revision_audit import response
    assert response()['passed']


def test_requires_fixed_trace():
    s=NITE(N=8,workers=1); v=s.initial(None,[1]); a=np.ones((8,8))
    with pytest.raises(ValueError,match='mean trace'):
        step_tensor_response(s,v,np.zeros_like(v),(a,a,a))


def test_alignment_derivative_zero_denominator():
    a=np.zeros((8,8))
    with pytest.raises(ValueError,match='denominator'):
        alignment_response(a,a,a,a,np.ones_like(a),a)
