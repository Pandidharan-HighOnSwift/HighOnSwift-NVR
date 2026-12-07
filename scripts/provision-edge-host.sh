#!/usr/bin/env bash
# Prepares an Ubuntu or Debian host for the HighOnSwift edge stack
# (docker-compose.edge.yml). Safe to run again: it changes only what differs.
#
#   sudo scripts/provision-edge-host.sh --dry-run --hdd /dev/disk/by-id/ata-XXXX
#
# Time: chrony follows in.pool.ntp.org. With --lan-ntp-server, this box (Edge
# Box #1) also serves time to the site's LAN, and keeps serving its own clock
# through internet outages, so cameras and boxes on site agree.
#
# Surveillance HDD: LUKS2 unlocked at boot with a key file from
# /etc/luks-keys (/etc/crypttab), and ext4 mounted at /mnt/surveillance-hdd
# (/etc/fstab). Both entries have nofail, so a dead HDD never stops the box
# from booting. The empty mount point is made immutable, so while the HDD is
# missing Docker cannot create folders there and record onto the SSD.
set -euo pipefail

readonly NTP_POOL=in.pool.ntp.org
readonly CHRONY_CONF=/etc/chrony/chrony.conf
readonly MAPPER_NAME=surveillance-hdd
readonly MOUNT_POINT=/mnt/surveillance-hdd
readonly KEY_DIR=/etc/luks-keys
readonly KEY_FILE=$KEY_DIR/surveillance-hdd.key
# the uid the edge containers run as
readonly MEDIA_UID=1000
readonly MARKER="# Managed by scripts/provision-edge-host.sh"

DRY_RUN=0
LAN_CIDR=""
HDD=""
FORMAT_HDD=0
HDD_OPENED=0

usage() {
	cat <<'EOF'
Usage: provision-edge-host.sh [options]

  --dry-run               Show what would change, and change nothing
  --lan-ntp-server CIDR   Serve time to this LAN, such as 192.168.1.0/24
                          (Edge Box #1 only)
  --hdd DEVICE            The surveillance HDD, best by id, such as
                          /dev/disk/by-id/ata-ST12000VN0008-XXXX. It must
                          already be LUKS unless --format-hdd is given.
  --format-hdd            Encrypt and format DEVICE. Refused unless the
                          device is blank (no partition table or file system).
  -h, --help              Show this help
EOF
}

log() { printf '==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() {
	printf 'ERROR: %s\n' "$*" >&2
	exit 1
}

# Runs a command, or only shows it with --dry-run.
run() {
	if ((DRY_RUN)); then
		printf '[dry-run]'
		printf ' %q' "$@"
		printf '\n'
	else
		"$@"
	fi
}

# Writes content (plus a final newline) to path when it differs.
# Returns 0 when the file changed, or would change with --dry-run.
write_file() {
	local path=$1 mode=$2 content=$3 tmp
	if [[ -f $path && "$(cat "$path")" == "$content" ]]; then
		return 1
	fi

	if ((DRY_RUN)); then
		printf '[dry-run] would write %s:\n' "$path"
		if [[ -f $path ]]; then
			diff -u "$path" <(printf '%s\n' "$content") || true
		else
			printf '%s\n' "$content" | sed 's/^/    /'
		fi
		return 0
	fi

	tmp=$(mktemp "$path.XXXXXX")
	printf '%s\n' "$content" >"$tmp"
	chmod "$mode" "$tmp"
	mv -f "$tmp" "$path"
	return 0
}

# Puts line into a table such as /etc/fstab, in place of the line whose
# field number `field` is `key`, keeping a .bak copy of the old table.
# Returns 0 when the table changed.
set_table_line() {
	local file=$1 field=$2 key=$3 line=$4 updated
	if [[ -s $file ]]; then
		updated=$(awk -v f="$field" -v k="$key" -v l="$line" '
			$0 !~ /^[[:space:]]*#/ && $f == k { if (!done) print l; done = 1; next }
			{ print }
			END { if (!done) print l }
		' "$file")
	else
		updated=$line
	fi

	if [[ -f $file && "$(cat "$file")" != "$updated" ]]; then
		run cp -p "$file" "$file.bak"
	fi
	write_file "$file" 0644 "$updated"
}

parse_args() {
	while (($#)); do
		case $1 in
		--dry-run) DRY_RUN=1 ;;
		--lan-ntp-server)
			(($# >= 2)) || die "--lan-ntp-server needs a CIDR, such as 192.168.1.0/24"
			LAN_CIDR=$2
			shift
			;;
		--lan-ntp-server=*) LAN_CIDR=${1#*=} ;;
		--hdd)
			(($# >= 2)) || die "--hdd needs a device"
			HDD=$2
			shift
			;;
		--hdd=*) HDD=${1#*=} ;;
		--format-hdd) FORMAT_HDD=1 ;;
		-h | --help)
			usage
			exit 0
			;;
		*) die "Unknown option: $1 (see --help)" ;;
		esac
		shift
	done

	if [[ -n $LAN_CIDR ]]; then
		local a b c d prefix
		IFS=./ read -r a b c d prefix <<<"$LAN_CIDR"
		local octet='(0|[1-9][0-9]{0,2})'
		if ! [[ $LAN_CIDR =~ ^($octet\.){3}$octet/(0|[1-9][0-9]?)$ ]] ||
			((a > 255 || b > 255 || c > 255 || d > 255)); then
			die "Not an IPv4 CIDR: $LAN_CIDR"
		fi
		# never serve time to the whole internet
		((prefix >= 8 && prefix <= 32)) || die "The LAN must be /8 or smaller: $LAN_CIDR"
	fi
	if ((FORMAT_HDD)) && [[ -z $HDD ]]; then
		die "--format-hdd needs --hdd DEVICE"
	fi
}

check_host() {
	[[ -r /etc/os-release ]] || die "Cannot tell the distribution: no /etc/os-release"
	local distro
	distro=$(. /etc/os-release && echo "${ID:-} ${ID_LIKE:-}")
	[[ " $distro " == *" debian "* || " $distro " == *" ubuntu "* ]] ||
		die "Only Ubuntu and Debian are supported, not: $distro"

	if ((EUID != 0)); then
		if ((DRY_RUN)); then
			warn "Not running as root, so some checks may be incomplete"
		else
			die "Run as root, such as with sudo"
		fi
	fi
}

ensure_packages() {
	local package missing=()
	for package in "$@"; do
		dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q 'install ok installed' ||
			missing+=("$package")
	done
	((${#missing[@]})) || return 0

	log "Installing ${missing[*]}"
	run apt-get update -qq
	run env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${missing[@]}"
}

configure_time() {
	log "Time: chrony following $NTP_POOL"
	ensure_packages chrony

	local conf
	conf="$MARKER. Local changes are overwritten.
pool $NTP_POOL iburst maxsources 4
keyfile /etc/chrony/chrony.keys
driftfile /var/lib/chrony/chrony.drift
logdir /var/log/chrony
maxupdateskew 100.0
# keep the hardware clock in step, and step the clock on the first updates
# only, never under running recordings
rtcsync
makestep 1 3
leapsectz right/UTC"

	if [[ -n $LAN_CIDR ]]; then
		log "Time: also serving $LAN_CIDR (Edge Box #1)"
		conf+="

# Edge Box #1 serves time to the site's LAN, and keeps serving its own clock
# through internet outages so that every camera and box on site agrees
allow $LAN_CIDR
local stratum 10"
	fi

	# keep the distribution's file once, for reference
	if [[ -f $CHRONY_CONF && ! -f $CHRONY_CONF.orig ]] && ! grep -qF "$MARKER" "$CHRONY_CONF"; then
		run cp -p "$CHRONY_CONF" "$CHRONY_CONF.orig"
	fi
	if write_file "$CHRONY_CONF" 0644 "$conf"; then
		run systemctl restart chrony
	fi
	run systemctl enable --now chrony

	# two time daemons would fight over the clock
	if command -v systemctl >/dev/null && systemctl is-enabled --quiet systemd-timesyncd 2>/dev/null; then
		run systemctl disable --now systemd-timesyncd
	fi

	if [[ -n $LAN_CIDR ]] && command -v ufw >/dev/null &&
		ufw status 2>/dev/null | grep -q '^Status: active'; then
		run ufw allow from "$LAN_CIDR" to any port 123 proto udp comment 'NTP for the site LAN'
	fi
}

ensure_key_file() {
	[[ -f $KEY_FILE ]] && return 0
	log "HDD: creating the key file $KEY_FILE"
	run install -d -m 0700 "$KEY_DIR"
	if ((DRY_RUN)); then
		printf '[dry-run] would write 4096 random bytes to %s\n' "$KEY_FILE"
	else
		(umask 077 && head -c 4096 /dev/urandom >"$KEY_FILE")
		chmod 0400 "$KEY_FILE"
	fi
}

# Encrypts and formats HDD, but only when it holds nothing at all.
format_hdd() {
	local signatures
	if ! signatures=$(wipefs --no-act "$HDD" 2>&1); then
		if ((DRY_RUN)); then
			warn "Cannot read $HDD, so assuming it is blank: $signatures"
			signatures=""
		else
			die "Cannot read $HDD: $signatures"
		fi
	fi
	[[ -z $signatures ]] ||
		die "$HDD is not blank, so it was not formatted. It holds:
$signatures"

	ensure_key_file
	log "HDD: encrypting $HDD with LUKS2 and formatting it as ext4"
	run cryptsetup luksFormat --type luks2 --batch-mode --key-file "$KEY_FILE" "$HDD"
	run cryptsetup open --key-file "$KEY_FILE" "$HDD" "$MAPPER_NAME"
	HDD_OPENED=1
	# one inode per MiB is plenty for recording segments
	run mkfs.ext4 -q -L surveillance -m 0 -T largefile "/dev/mapper/$MAPPER_NAME"
	log "HDD: add a recovery passphrase and keep it off the box:"
	log "    cryptsetup luksAddKey --key-file $KEY_FILE $HDD"
}

configure_hdd() {
	[[ -b $HDD ]] || die "$HDD is not a block device"
	log "HDD: $HDD ($(lsblk -dno SIZE "$HDD" 2>/dev/null | tr -d ' ' || echo 'size unknown'))"

	local packages=(cryptsetup)
	# newer releases ship the crypttab support of systemd separately
	if apt-cache show systemd-cryptsetup >/dev/null 2>&1; then
		packages+=(systemd-cryptsetup)
	fi
	ensure_packages "${packages[@]}"

	local type
	type=$(blkid -p -s TYPE -o value "$HDD" 2>/dev/null || true)
	if [[ $type == crypto_LUKS ]]; then
		ensure_key_file
		if ! ((DRY_RUN)) && ! cryptsetup open --test-passphrase --key-file "$KEY_FILE" "$HDD"; then
			die "$KEY_FILE does not unlock $HDD. Add it with (asks for a current passphrase):
    cryptsetup luksAddKey $HDD $KEY_FILE"
		fi
	elif ((FORMAT_HDD)); then
		format_hdd
	else
		die "$HDD is not LUKS-encrypted. To encrypt and format it, which is only
allowed when it is blank, run again with --format-hdd"
	fi

	local uuid
	uuid=$(cryptsetup luksUUID "$HDD" 2>/dev/null) || uuid="<luks-uuid>"

	log "HDD: unlocking at boot (/etc/crypttab) and mounting at $MOUNT_POINT (/etc/fstab)"
	set_table_line /etc/crypttab 1 "$MAPPER_NAME" \
		"$MAPPER_NAME UUID=$uuid $KEY_FILE luks,nofail" || true
	set_table_line /etc/fstab 2 "$MOUNT_POINT" \
		"/dev/mapper/$MAPPER_NAME $MOUNT_POINT ext4 defaults,noatime,nofail,x-systemd.device-timeout=30s 0 2" || true
	run systemctl daemon-reload

	if ! mountpoint -q "$MOUNT_POINT"; then
		run mkdir -p "$MOUNT_POINT"
		if [[ -n $(ls -A "$MOUNT_POINT" 2>/dev/null) ]]; then
			warn "$MOUNT_POINT already holds files on the SSD. Move them away, then run again."
		elif [[ $(lsattr -d "$MOUNT_POINT" 2>/dev/null) != *i* ]]; then
			# an unmounted HDD must not leave a writable folder on the SSD
			run chattr +i "$MOUNT_POINT" ||
				warn "Could not make $MOUNT_POINT immutable; recordings may land on the SSD while the HDD is missing"
		fi

		if ! ((HDD_OPENED)) && [[ ! -e /dev/mapper/$MAPPER_NAME ]]; then
			run cryptsetup open --key-file "$KEY_FILE" "$HDD" "$MAPPER_NAME"
		fi
		run mount "$MOUNT_POINT"
	fi

	local folder
	for folder in recordings exports; do
		run install -d -o "$MEDIA_UID" -g "$MEDIA_UID" -m 0755 "$MOUNT_POINT/$folder"
	done
}

main() {
	parse_args "$@"
	check_host
	if ((DRY_RUN)); then
		log "Dry run: nothing will be changed"
	fi

	configure_time

	if [[ -n $HDD ]]; then
		configure_hdd
	else
		log "HDD: no --hdd given, skipped"
	fi

	log "Done"
}

main "$@"
