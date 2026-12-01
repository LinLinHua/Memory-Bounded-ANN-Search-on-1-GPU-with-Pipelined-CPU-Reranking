#!/usr/bin/env python3
"""CPU regression checks for baseline postprocessing (no CUDA/library imports).

Exercises the actual helpers extracted from their source files. Requires NumPy
and a C++ compiler, not Faiss, cuVS or a GPU.
"""
import ast
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check_python(name):
    tree = ast.parse((ROOT / 'src' / name).read_text())
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name in {'recall_at_10', 'exact_rerank'}]
    ns = {'np': np}
    exec(compile(ast.Module(body=helpers, type_ignores=[]), name, 'exec'), ns)
    base = np.arange(24, dtype=np.float32).reshape(12, 2)
    query = base[:1]
    # Too few valid neighbors, duplicates and both signed/positive sentinels.
    candidates = np.array([[3, 1, 1, -1, 12, 2**32 - 1, 0]], dtype=np.int64)
    got = ns['exact_rerank'](base, query, candidates)
    np.testing.assert_array_equal(got, [[0, 1, 3, -1, -1, -1, -1, -1, -1, -1]])
    truth = np.arange(10).reshape(1, 10)
    assert ns['recall_at_10'](got, truth) == 0.3
    print(f'PASS {name}: missing candidates, sentinels and duplicate IDs')


def function_source(text, name):
    start = text.index('std::vector<int64_t> ' + name + '(')
    begin = text.index('{', start)
    depth = 1
    end = begin + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


def check_cpp():
    text = (ROOT / 'src/cuvs_rabitq_bench.cu').read_text()
    code = '''#include <vector>
#include <algorithm>
#include <unordered_set>
#include <cstdint>
#include <cassert>
'''
    code += function_source(text, 'approximate_top10') + '\n'
    code += function_source(text, 'exact_rerank') + '\n'
    code += '''int main() {
    std::vector<int64_t> ids{11,10,9,8,7,6,5,4,3,2,1,0};
    std::vector<float> estimates;
    for (auto id : ids) estimates.push_back(float(id));
    auto top = approximate_top10(ids, estimates, 12, 1);
    for (int i=0;i<10;++i) assert(top[i] == i);
    std::vector<float> base{0,1,2,3};
    std::vector<float> query{0};
    auto refined = exact_rerank(base,query,1,{3,1,1,-1,4,0},6,1);
    assert(refined[0]==0 && refined[1]==1 && refined[2]==3 && refined[3]==-1);
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        source, binary = Path(tmp)/'check.cpp', Path(tmp)/'check'
        source.write_text(code)
        subprocess.run(['c++', '-std=c++17', '-Wno-unknown-pragmas', str(source), '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True)
    print('PASS RaBitQ: unsorted approximate candidates and rerank sentinels')


if __name__ == '__main__':
    check_python('faiss_baseline.py')
    check_python('cuvs_baseline.py')
    check_cpp()
