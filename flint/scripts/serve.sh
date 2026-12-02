#!/bin/sh
set -e
cd "$(dirname "$0")/.."
make
exec node server/server.mjs
