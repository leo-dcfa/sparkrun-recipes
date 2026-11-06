#!/usr/bin/env bash
# Stop this lane's container, by its exact name only.
docker stop arete-27b 2>/dev/null || true
docker container rm arete-27b 2>/dev/null || true
