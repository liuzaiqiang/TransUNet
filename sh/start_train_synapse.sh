#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/medical_train.sh" Synapse
