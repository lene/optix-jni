#!/bin/sh
# Suite: mima (optix-jni#76). Binary compatibility against the last published release
# (build.sbt `mimaPreviousArtifacts`); an intentional break is a filter there, with its reason.
set -u
. ./standards/hooks/lib.sh

echo "=== MiMa ==="
VERSION=$(sed -n 's/^version := "\(.*\)"$/\1/p' build.sbt)
LAST=$(git tag --list '[0-9]*.[0-9]*.[0-9]*' --sort=-v:refname | grep -v -x -F "$VERSION" | head -1)
if [ -z "$LAST" ]; then
  echo "MiMa: no release tag in this clone (fetch the tags: git fetch --tags)"
  suite_fail mima 1 "no release tag"
  exit 1
fi
echo "MiMa: against the last published release $LAST"
if sbt -batch mimaReportBinaryIssues; then
  echo "MiMa: OK"
  suite_pass mima
else
  echo "MiMa: FAILED (unfiltered binary incompatibility with the previous release)"
  suite_fail mima 1 "mimaReportBinaryIssues"
  exit 1
fi
