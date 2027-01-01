//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package config

import "github.com/tdrn-org/go-llm"

// Embedder configures a specific embedding configuration.
type Embedder struct {
	// Name used to reference this embedding.
	Name string `toml:"name"`
	// AccountName defines the name of the account to execute this embedding.
	AccountName string `toml:"account"`
	// Model defines the name of the model for this embedding.
	Model string `toml:"model"`
	// Dimension defines the dimension for this embedding.
	Dimension int `toml:"dimension"`
}

// NewTextEmbedder creates the [llm.TextEmbedder] instance for this configuration.
func (cfg *Embedder) NewTextEmbedder(providerResolver func(name string) (llm.Provider, error)) (llm.TextEmbedder, error) {
	provider, err := providerResolver(cfg.AccountName)
	if err != nil {
		return nil, err
	}
	return provider.NewTextEmbedder(cfg.Model, cfg.Dimension), nil
}
