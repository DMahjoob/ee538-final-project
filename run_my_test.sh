#!/bin/sh
# Runs qlinear on test_data/x.txt and test_data/w.txt with every operator.
# Works from any directory; builds the project first if it hasn't been built.
set -e
cd "$(dirname "$0")"

if [ ! -x build/qlinear ]; then
    cmake -S . -B build -DBUILD_TESTING=ON
    cmake --build build
fi

./build/qlinear run --x test_data/x.txt --w test_data/w.txt --kernel all
