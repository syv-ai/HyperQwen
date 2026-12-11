"""The serving path must use the patched JSON encoder, including NumPy support."""
import json

import numpy as np
from vllm.entrypoints.serve.utils import api_utils

import meteorjson

assert api_utils.orjson.dumps is meteorjson.dumps
response = api_utils.create_json_response({42: np.array([1, 2])})
assert json.loads(response.body) == {"42": [1, 2]}
