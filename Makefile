.DEFAULT_GOAL := help

# Faster local release builds (override on CLI if you want full fat LTO).
RELEASE_ENV := CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
ifeq ($(shell uname -s),Linux)
  ifneq ($(wildcard /usr/lib/gcc),)
    export GCC_EXEC_PREFIX ?= /usr/lib/gcc/
  endif
endif
BINS := -p spec-ai-next -p spec-ai-otel-relay
COV_CRATES ?= spec-ai-next spec-ai-dev spec-ai-otel-relay spec-ai-otel spec-ai-analytics
COV_PKG_FLAGS := $(foreach c,$(or $(CRATES),$(COV_CRATES)),-p $(c))
COV_FLAGS := --locked --ignore-filename-regex 'tests?\.rs$$' \
	$(if $(MIN),--fail-under-lines $(MIN),) \
	$(if $(MISSING),--show-missing-lines,) \
	$(if $(HTML),--html --open,) \
	$(ARGS)

.PHONY: help run build install fmt fmt-check lint test test-ci cov cov-html cov-setup clean

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

run: ## Start the local spec-ai web dashboard
	cargo run --locked -p spec-ai -- $(ARGS)

build: ## Build release binaries (spec-ai-next, spec-ai-otel-relay)
	$(RELEASE_ENV) cargo build --release --locked $(BINS)

install: ## Install spec-ai-next and spec-ai-otel-relay into ~/.cargo/bin
	$(RELEASE_ENV) cargo install --path crates/spec-ai-next --locked
	$(RELEASE_ENV) cargo install --path crates/spec-ai-otel-relay --locked

fmt: ## Format all workspace crates
	cargo fmt --all

fmt-check: ## Check formatting across workspace
	cargo fmt-check

lint: ## Run workspace clippy lints (-D warnings)
	cargo lint

test: ## Run unit and integration tests for active workspace crates
	cargo test --locked -p spec-ai-next -p spec-ai-dev -p spec-ai-otel-relay -p spec-ai-otel -p spec-ai-analytics

test-ci: ## Run full workspace CI test suite via nextest
	cargo test-ci

cov: ## Run scoped local coverage via cargo-llvm-cov + nextest (CRATES="...", MIN=80, MISSING=1, HTML=1, ARGS="...")
	cargo llvm-cov nextest $(COV_PKG_FLAGS) $(COV_FLAGS)

cov-html: ## Generate and open HTML coverage report for scoped crates (CRATES="...")
	$(MAKE) cov HTML=1

cov-setup: ## Install llvm-tools-preview, cargo-llvm-cov, and cargo-nextest
	rustup component add llvm-tools-preview
	cargo install cargo-llvm-cov cargo-nextest --locked

clean: ## Clean Cargo build artifacts
	cargo clean
