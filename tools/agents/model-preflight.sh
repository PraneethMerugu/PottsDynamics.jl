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
# Fetch origin first: with a stale origin/main, commits of main count as the branch's own.
# Run it before a squash as well as after: a squash drops the history that it reads.
#
# Known limits. A web address with a /home/ part is reported as a local path, and a four-part
# number (a version or a section) as an IP address; reword it, because an exception could hide
# a real one. Mail and IP addresses inside binary files, and commit
# author fields, are not checked.
#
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
# in a TSV, a tab at the end of a line is an empty last column
space=$(g diff --check "$base" HEAD -- ':!*.tsv'; g -c core.whitespace=-blank-at-eol diff --check "$base" HEAD -- '*.tsv')
[ -z "$space" ] || { fail "whitespace (git diff --check)"; grep -E '^[^ +-].*:[0-9]+:' <<< "$space" | indent; }

# --- Protected paths. --no-renames: a moved engine file shows its old path too.
changed=$(g diff --no-renames --name-only "$base" HEAD)
! grep -q '^"' <<< "$changed" ||
    fail "a changed path has a quote, a backslash or a control character in its name, which hides it from the checks below: rename it"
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
octet='(25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])'
ip="(^|[^0-9.])($octet\\.){3}$octet([^0-9.]|\\.[^0-9]|\\.?\$)"
text="$names|$email|$ip"
public='s/(^|[^0-9.])(127\.[0-9]+\.[0-9]+\.[0-9]+|0\.0\.0\.0)([^0-9.]|$)/\1\3/g; s/[A-Za-z0-9._%+-]+@(users\.noreply\.github|example)\.(com|org)//g; s/noreply@anthropic\.com//g; s/git@github\.com//g'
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
            } | sed -E "$public" | grep -aE "$text"
            # binary files as text, for paths and names only: random bytes can look like an address
            added --text "$c" | grep -aE "$names"
        } | cut -f1 | sort -u | while IFS= read -r f; do
            grep -qE "$text" <<< "$f" && f="(a file whose name is the leak)"
            echo "${c:0:9} $f"
        done
    done
)
[ -z "$leaks" ] || { fail "privacy: user, host, local path, mail or IP address in the history (squash before the first push):"; indent <<< "$leaks"; }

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
# the names in the top-level array `not_committed`: hashed files that were left out on purpose
omitted() {
    git show "HEAD:$1" | awk '
        /^[ \t]*\[/ && !on { exit }
        /^[ \t]*not_committed[ \t]*=/ { on = 1; sub(/^[^=]*=/, "") }
        on { sub(/#.*/, ""); print; if (/\]/) exit }' | grep -oE "\"[^\"]+\"|'[^']+'" | sed 's/^.//; s/.$//'
}
# a commit of HEAD's history that has one of these paths. In a shallow clone, never "none".
ever_committed() {
    [ "$(git rev-parse --is-shallow-repository)" = false ] || return 0
    [ -n "$(git --literal-pathspecs log --full-history -1 --format=%h HEAD -- "$@")" ]
}
# the content hashes of every file that HEAD's history has under a directory, under any name
contents() {
    git rev-list --full-history --objects HEAD -- "$1" | cut -d' ' -f1 |
        git cat-file --batch-check='%(objecttype) %(objectname)' | sed -n 's/^blob //p' | sort -u |
        while IFS= read -r o; do git cat-file blob "$o" | sha256sum | cut -d' ' -f1; done
}
# the lines of stdin below a directory, relative to it
below() { D="$1/" awk 'index($0, ENVIRON["D"]) == 1 { print substr($0, length(ENVIRON["D"]) + 1) }'; }
all_records=$({ g ls-tree -r --name-only HEAD -- "$data"; g ls-tree -r --name-only "$base" -- "$data"; } |
    sed -n 's|/provenance\.toml$||p' | sort -u)
# data/<NN>, which has the scripts/ of a record; a superseded record can be one level deeper
model_dir() { cut -d/ -f1-5 <<< "$1"; }
records=$(
    while IFS= read -r r; do
        [ -n "$r" ] || continue
        # touched: a file of the record, a script beside it, or a source file that it hashes
        if grep -qF "$r/" <<< "$changed" || grep -qE "^$(model_dir "$r")/(scripts/|[^/]+$)" <<< "$changed"; then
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
    # a record that is already published can only be noted
    published=0
    gap=fail
    if git cat-file -e "$base:$p" 2>/dev/null; then published=1; gap="echo NOTE"; fi
    unread=$(git show "HEAD:$p" | grep -oE '^[ \t]*\[+[^]]*sha256[^]]*\]+' | tr -d ' \t' | grep -vxF '[sha256]' | paste -sd' ')
    [ -z "$unread" ] || echo "NOTE record $short: not read, use [sha256]: $unread"
    now=$(hashes HEAD "$p")
    before=$(hashes "$base" "$p")
    listed=$(cut -f1 <<< "$now")
    no_row() { grep -vxE 'provenance\.toml|README\.md|SHA256SUMS' | grep -vxF -- "$listed"; }
    unhashed=$(g ls-tree -r --name-only HEAD -- "$r/" | below "$r" | no_row)
    if [ $published = 1 ]; then
        edited=$(below "$r" <<< "$changed" | no_row)
        [ -z "$edited" ] || { echo "CHECK record $short: published files without a [sha256] row changed:"; indent <<< "$edited"; }
        unhashed=$(grep -vxF -- "$edited" <<< "$unhashed")
    fi
    if [ -z "$now" ] && [ -z "$before" ]; then
        if [ $published = 1 ]; then
            echo "NOTE record $short: older record without a [sha256] table, not checked"
        else
            fail "record $short: no [sha256] table"
        fi
        continue
    fi
    while IFS=$'\t' read -r name _; do
        [ -z "$name" ] || grep -qxF -- "$name" <<< "$listed" ||
            fail "record $short: $name was removed from the [sha256] table"
    done <<< "$before"
    [ -z "$before" ] || [ "$before" = "$now" ] ||
        echo "CHECK record $short: the [sha256] table changed since the base"
    [ -z "$unhashed" ] || { $gap "record $short: committed files without a [sha256] row:"; indent <<< "$unhashed"; }
    grep -q '^src/' <<< "$listed" || $gap "record $short: no [sha256] row for the model source (src/...)"
    left_out=$(omitted "$p")
    while IFS= read -r name; do
        [ -z "$name" ] || grep -qxF -- "$name" <<< "$listed" ||
            fail "record $short: $name is in not_committed but has no [sha256] row"
        [[ $name != src/* ]] || fail "record $short: $name is a model source and cannot be in not_committed"
    done <<< "$left_out"
    [ -z "$left_out" ] || history=$(contents "$(model_dir "$r")")
    n_out=0
    while IFS=$'\t' read -r name want; do
        [ -n "$name" ] || continue
        [ "$name" != BAD ] || { fail "record $short: unreadable [sha256] row"; continue; }
        file=
        # only scripts and sources are outside the record: a table that moved is a missing table
        places=("$r/$name")
        case $name in
            scripts/*) places+=("$(model_dir "$r")/$name") ;;
            src/* | reproductions/*/scripts/*) places+=("lib/PottsModels/$name") ;;
        esac
        for f in "${places[@]}"; do
            in_head "$f" && { file=$f; break; }
        done
        if [ -z "$file" ] && grep -qxF -- "$name" <<< "$left_out" && [[ $name != src/* ]] &&
            ! ever_committed "${places[@]}" && ! grep -qxF -- "$want" <<< "$history"; then
            n_out=$((n_out + 1))
        elif [ -z "$file" ]; then
            fail "record $short: hashed file $name is not in the commit"
        elif [ "$(git show "HEAD:$file" | sha256sum | cut -d' ' -f1)" != "$want" ]; then
            case $file in
                "$r"/*) fail "record $short: $name does not match its hash" ;;
                *) echo "CHECK record $short: $name changed after the runs; the page must say how" ;;
            esac
        fi
    done <<< "$now"
    [ $n_out = 0 ] || echo "CHECK record $short: $n_out hashed files declared not_committed; the page must say so"
done <<< "$records"

# a record that the branch added and then removed (one of the base fails above)
while IFS= read -r p; do
    [ -n "$p" ] && ! in_head "$p" && ! git cat-file -e "$base:$p" 2>/dev/null || continue
    r=$(dirname "$p")
    if [ -n "$(g ls-tree -r --name-only HEAD -- "$r/")" ]; then
        echo "CHECK ${r#"$data"/}: the branch deleted its provenance.toml and kept other files, which are not checked"
    else
        echo "NOTE ${r#"$data"/}: record added and removed in the branch"
    fi
done < <(g log --full-history -m --no-renames --diff-filter=A --format= --name-only "$base"..HEAD -- "$data" |
    grep '/provenance\.toml$' | sort -u)
while IFS= read -r d; do
    up=$d
    # `.`: a path that Git quotes (it fails above) starts with a quote and never meets $data
    while [ "$up" != "$data" ] && [ "$up" != . ] && ! in_head "$up/provenance.toml"; do up=$(dirname "$up"); done
    [ "$up" != "$data" ] || echo "NOTE ${d#"$data"/}: tables without a provenance.toml, not checked"
done < <(g diff --no-renames --name-only --diff-filter=d "$base" HEAD -- "$data/**/*.tsv" "$data/**/*.csv" | sed 's|/[^/]*$||' | sort -u)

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
