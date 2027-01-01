//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

// Package config provides helper types and functions account and
// service configuration.
package config

// Config defines a full configuration of service Accounts as well
// as defined LLM services based on these accounts.
type Config struct {
	// Accounts contains the configured provider accounts (e.g. Ollama).
	Accounts []Account `toml:"account"`
	// Embedders contains the configured embedder setups (account, model, etc.).
	Embedders []Embedder `toml:"embedder"`
}
