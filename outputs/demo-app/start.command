#!/bin/zsh
set -e
app_dir="${0:A:h}"
project_dir="${app_dir:h:h}"
python_bin="$project_dir/work/replication-venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  print 'The replication environment is missing. Follow outputs/demo-app/README.md first.'
  exit 1
fi
exec "$python_bin" "$app_dir/server.py" --port "${1:-8765}"
