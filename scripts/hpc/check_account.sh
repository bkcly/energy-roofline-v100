# Sourced by the other scripts: stop if the course account is not set.
if [ -z "$ER_ACCOUNT" ] || [ "$ER_ACCOUNT" = "CHANGE_ME" ]; then
  echo "ER_ACCOUNT is not set in scripts/hpc/config.sh."
  echo "Find the course project code with:  sacctmgr -nP show assoc user=\$USER format=account,partition"
  exit 1
fi
