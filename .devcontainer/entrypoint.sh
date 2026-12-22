#!/usr/bin/env bash
set -euo pipefail

username="${CONTAINER_USER:?CONTAINER_USER must name the development user}"
workspace=/workspace

if [[ "$(id -u)" -ne 0 ]]; then
    exec "$@"
fi

if [[ -d "$workspace" && "$(stat -c '%u' "$workspace")" -ne 0 ]]; then
    host_uid="$(stat -c '%u' "$workspace")"
    host_gid="$(stat -c '%g' "$workspace")"
else
    host_uid="$(id -u "$username")"
    host_gid="$(id -g "$username")"
fi

host_groupname="$(awk -F: -v gid="$host_gid" '$3 == gid { print $1; exit }' /host/group)"
if [[ -z "$host_groupname" ]]; then
    host_groupname="$(getent group "$host_gid" | cut -d: -f1 || true)"
fi
if [[ -z "$host_groupname" ]]; then
    host_groupname="$(id -gn "$username")"
fi

current_uid="$(id -u "$username")"
current_gid="$(id -g "$username")"
group_with_gid="$(getent group "$host_gid" | cut -d: -f1 || true)"
group_with_name="$(getent group "$host_groupname" | cut -d: -f1 || true)"

if [[ -n "$group_with_gid" && "$group_with_gid" != "$host_groupname" ]]; then
    if [[ -n "$group_with_name" ]]; then
        printf 'Cannot map host group %s (%s): both group name and GID already exist.\n' \
            "$host_groupname" "$host_gid" >&2
        exit 1
    fi
    groupmod --new-name "$host_groupname" "$group_with_gid"
elif [[ -z "$group_with_gid" && -n "$group_with_name" ]]; then
    groupmod --gid "$host_gid" "$host_groupname"
elif [[ -z "$group_with_gid" && -z "$group_with_name" ]]; then
    groupadd --gid "$host_gid" "$host_groupname"
fi
if [[ "$host_gid" -ne "$current_gid" ]]; then
    usermod --gid "$host_groupname" "$username"
fi

if [[ "$host_uid" -ne "$current_uid" ]]; then
    usermod --uid "$host_uid" --non-unique "$username"
fi

chown -R "$host_uid:$host_gid" "/home/$username"

exec gosu "$username" "$@"
