#!/bin/bash
# Mechanical checks of a model branch, at its committed HEAD. Changes nothing.
#
#   tools/agents/model-preflight.sh [--coordinator] <worktree> [base]     (base: origin/main)
#
# FAIL   the branch must not be handed off or pushed (exit 1)
# CHECK  allowed only when the page says how the result is unaffected
# NOTE   information
#
# --coordinator allows the files that only the coordinator edits. DECISIONS.md may then only
# gain lines. No Julia runs except Runic, on the changed .jl files that CI also checks.
# POTTS_PREFLIGHT_JULIA replaces the Julia launcher (test-preflight.sh uses a stub).
set -uo pipefail
export LC_ALL=C

usage() { echo "usage: model-preflight.sh [--coordinator] <worktree> [base]" >&2; exit 2; }
coordinator=0
args=()
for a in "$@"; do
    case $a in
        --coordinator) coordinator=1 ;;
        -*) usage ;;
        *) args+=("$a") ;;
    esac
done
[ ${#args[@]} -ge 1 ] && [ ${#args[@]} -le 2 ] || usage
cd "${args[0]}" 2>/dev/null && top=$(git rev-parse --show-toplevel 2>/dev/null) && cd "$top" ||
    { echo "model-preflight: not a git worktree: ${args[0]}" >&2; exit 2; }
base=$(git merge-base HEAD "${args[1]:-origin/main}" 2>/dev/null) ||
    { echo "model-preflight: no merge base with ${args[1]:-origin/main}" >&2; exit 2; }

bad=0
fail() { echo "FAIL $*"; bad=1; }
indent() { sed 's/^/       /'; }
# git with the user's diff settings neutralized, so that the output can be parsed
g() { git -c core.quotepath=off -c diff.noprefix=false -c diff.mnemonicPrefix=false -c color.ui=never "$@"; }

[ -z "$(git status --porcelain)" ] || fail "worktree not clean: only committed content is checked"
g diff --check "$base" HEAD > /dev/null ||
    { fail "whitespace (git diff --check)"; g diff --check "$base" HEAD | grep -E '^[^ +-].*:[0-9]+:' | indent; }

# --- Protected paths. --no-renames: a moved engine file shows its old path too.
changed=$(g diff --no-renames --name-only "$base" HEAD)
decisions=docs/design/DECISIONS.md
protected='^(src|ext|lib/(CorePotts|LatticeFields|LatticePDE)|test/(runner|shared)|\.github|tools|\.claude/agents|docs/(agent-memory|references))/'
protected+='|(^|/)(Project\.toml|test_groups\.toml|kaimon\.toml|Manifest[^/]*\.toml|AGENTS\.md|CLAUDE\.md|MEMORY\.md)$'
protected+='|(^|/)DECISIONS[^/]*$|^docs/design/AUTONOMY\.md$|(^|/)author-questions/'
hits=$(grep -E "$protected" <<< "$changed")
if [ $coordinator = 1 ]; then
    hits=$(grep -vE '^(docs/design/(DECISIONS|DECISIONS-INDEX|ROADMAP)\.md|AGENTS\.md|CLAUDE\.md|docs/agent-memory/.*)$' <<< "$hits")
    removed=$(g diff --no-renames --numstat "$base" HEAD -- "$decisions" | cut -f2)
    [ "${removed:-0}" = 0 ] || fail "$decisions is append-only: $removed lines removed or changed"
fi
[ -z "$hits" ] || { fail "protected paths:"; indent <<< "$hits"; }

# --- Privacy, in every commit: a leak that a later commit removes is still in the history.
# Prints the commit and the file, never the text. The names come from this host.
quote() { sed 's/[][\.*^$+?(){}|]/\\&/g' <<< "$1"; }
words=()
user=$(id -un)
mail=$(git config user.email | cut -d@ -f1)
host=$(hostname)
# a host name is often "<user>-<machine>": the machine part alone is a leak too
for w in "$user" "$mail" "$host" "${host%%.*}" "${host#"$user"-}"; do
    case $w in
        '' | ? | ?? | ??? | root | user | runner | ubuntu | localhost | *+*) ;;   # generic, or a noreply address
        *) words+=("$(quote "$w")") ;;
    esac
done
names='/(home|Users)/[A-Za-z0-9_.-]|[A-Za-z]:\\Users\\'
for w in "${words[@]}"; do names+="|(^|[^A-Za-z0-9_])$w([^A-Za-z0-9_]|\$)"; done
email='[A-Za-z0-9._%+-]*[A-Za-z0-9]@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}'
public='s/[A-Za-z0-9._%+-]+@(users\.noreply\.github|example)\.(com|org)//g; s/noreply@anthropic\.com//g; s/git@github\.com//g'
# "<file> TAB <added line>" for a commit; in a merge, only the lines that no parent has
added() {
    g show --no-ext-diff --no-textconv --no-renames --format= -U0 -c "$@" | awk '
        /^diff / { hunk = 0; file = "(unknown file)"; next }
        !hunk && /^\+\+\+ / { file = substr($0, 5); sub(/^b\//, "", file); sub(/\t$/, "", file); next }
        /^@@/ { hunk = 1; n = match($0, /[^@]/) - 2; next }
        hunk && substr($0, 1, n) ~ /^\++$/ { print file "\t" substr($0, n + 1) }'
}
leaks=$(
    for c in $(git rev-list --reverse "$base"..HEAD); do
        {
            {
                git show -s --format=%B "$c" | sed 's/^/(commit message)\t/'
                g show --no-renames --format= --name-only -c "$c" | sed 's/$/\t/'
                added "$c"
            } | sed -E "$public" | grep -aE "$names|$email"
            # binary files as text, for paths and names only: random bytes can look like an address
            added --text "$c" | grep -aE "$names"
        } | cut -f1 | sort -u | while IFS= read -r f; do
            grep -qE "$names|$email" <<< "$f" && f="(a file whose name is the leak)"
            echo "${c:0:9} $f"
        done
    done
)
[ -z "$leaks" ] || { fail "privacy: user, host, local path or mail address in the history (squash before the first push):"; indent <<< "$leaks"; }

# --- Records: each touched record directory against the [sha256] table of its
# provenance.toml, whether or not that file changed.
data=lib/PottsModels/reproductions/data
in_head() { git cat-file -e "HEAD:$1" 2>/dev/null; }
# "name TAB hash" of the [sha256] table; "BAD TAB line" for a row that does not parse.
# Only that table: keys such as `manifest_sha256` elsewhere are not file names.
hashes() {
    git show "$1:$2" 2>/dev/null | awk '
        /^[ \t]*\[/ { on = ($0 ~ /^[ \t]*\[[ \t]*sha256[ \t]*\][ \t\r]*(#.*)?$/); next }
        !on || /^[ \t\r]*(#.*)?$/ { next }
        {
            line = $0; sub(/^[ \t]*/, ""); sub(/[ \t\r]*(#.*)?$/, "")
            if (match($0, /[ \t]*=[ \t]*["\047][0-9a-f]+["\047]$/)) {
                name = substr($0, 1, RSTART - 1); hash = substr($0, RSTART)
                gsub(/^["\047]|["\047]$/, "", name); gsub(/[^0-9a-f]/, "", hash)
                if (length(hash) == 64 && name != "") { print name "\t" hash; next }
            }
            print "BAD\t" line
        }'
}
all_records=$({ git ls-tree -r --name-only HEAD -- "$data"; git ls-tree -r --name-only "$base" -- "$data"; } |
    grep '/provenance\.toml$' | sort -u | xargs -r -n1 dirname)
records=$(
    while IFS= read -r r; do
        [ -n "$r" ] || continue
        # touched: a file of the record, a script beside it, or a source file that it hashes
        if grep -qF "$r/" <<< "$changed" || grep -qE "^$(dirname "$r")/(scripts/|[^/]+$)" <<< "$changed"; then
            echo "$r"
        else
            hashes HEAD "$r/provenance.toml" | cut -f1 | grep '^src/' | while IFS= read -r s; do
                grep -qxF "lib/PottsModels/$s" <<< "$changed" && echo "$r"
            done
        fi
    done <<< "$all_records" | sort -u
)
while IFS= read -r r; do
    [ -n "$r" ] || continue
    p=$r/provenance.toml
    short=${r#"$data"/}
    in_head "$p" || { fail "record $short: provenance.toml was deleted"; continue; }
    now=$(hashes HEAD "$p")
    before=$(hashes "$base" "$p")
    if [ -z "$now" ] && [ -z "$before" ]; then
        if git cat-file -e "$base:$p" 2>/dev/null; then
            echo "NOTE record $short: older record without a [sha256] table, not checked"
        else
            fail "record $short: no [sha256] table"
        fi
        continue
    fi
    while IFS=$'\t' read -r name _; do
        [ -z "$name" ] || grep -qxF -- "$name" <<< "$(cut -f1 <<< "$now")" ||
            fail "record $short: $name was removed from the [sha256] table"
    done <<< "$before"
    [ -z "$before" ] || [ "$before" = "$now" ] ||
        echo "CHECK record $short: the [sha256] table changed since the base"
    while IFS=$'\t' read -r name want; do
        [ -n "$name" ] || continue
        [ "$name" != BAD ] || { fail "record $short: unreadable [sha256] row"; continue; }
        file=
        for f in "$r/$name" "$(dirname "$r")/$name" "lib/PottsModels/$name"; do
            in_head "$f" && { file=$f; break; }
        done
        if [ -z "$file" ]; then
            fail "record $short: hashed file $name is not in the commit"
        elif [ "$(git show "HEAD:$file" | sha256sum | cut -d' ' -f1)" != "$want" ]; then
            case $file in
                "$r"/*) fail "record $short: $name does not match its hash" ;;
                *) echo "CHECK record $short: $name changed after the runs; the page must say how" ;;
            esac
        fi
    done <<< "$now"
done <<< "$records"

# --- Runic, on the files that CI checks
mapfile -t jl < <(g diff --no-renames --name-only --diff-filter=d "$base" HEAD -- '*.jl' ":!$data/**" ':!docs/references/**')
if [ ${#jl[@]} -gt 0 ]; then
    julia=${POTTS_PREFLIGHT_JULIA:-$HOME/potts-queue/julia-scoped.sh}
    out=$(timeout -s KILL 900 "$julia" --startup-file=no --project=.github/ci/runic -e '
        using Pkg
        Pkg.instantiate(; io = devnull)
        using Runic
        exit(Runic.main(["--check", "--diff", ARGS...]))' -- "${jl[@]}" 2>&1) ||
        { fail "Runic did not pass on ${#jl[@]} changed .jl files:"; tail -n 40 <<< "$out" | indent; }
fi

[ $bad = 0 ] && echo "preflight OK (base ${base:0:9}, HEAD $(git rev-parse --short=9 HEAD), ${#jl[@]} .jl files)"
exit $bad
