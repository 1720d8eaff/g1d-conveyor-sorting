#!/usr/bin/env python3
"""Explicitly compile the thin bridge against installed OMPL; no downloads."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ompl-prefix', type=Path, default=Path('/opt/ros/humble'))
    parser.add_argument('--eigen-include', type=Path, default=Path('/usr/include/eigen3'))
    parser.add_argument('--output', type=Path, default=ROOT/'.tools/ompl/libconveyor_ompl.so')
    args = parser.parse_args()
    includes = sorted(args.ompl_prefix.glob('include/ompl-*/ompl/base/SpaceInformation.h'))
    libraries = sorted(args.ompl_prefix.glob('lib/**/libompl.so'))
    if not includes or not libraries or not (args.eigen_include/'Eigen/Core').is_file():
        parser.error('Installed OMPL headers/library and Eigen3 are required; nothing was installed.')
    include, library = includes[-1].parents[2], libraries[0].parent
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name+f'.{os.getpid()}.tmp')
    command = [*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++17', '-O2', '-fPIC', '-shared',
               str(ROOT/'tools/native/conveyor_ompl.cpp'), '-I'+str(include), '-I'+str(args.eigen_include),
               '-L'+str(library), '-Wl,-rpath,'+str(library), '-lompl', '-o', str(temporary)]
    try:
        subprocess.run(command, check=True)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(output)


if __name__ == '__main__':
    main()
