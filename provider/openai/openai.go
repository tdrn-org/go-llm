//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

// Package google implements access to OpenAI compatible LLM services.
package openai

import (
	"log/slog"
	"net/url"

	"github.com/sashabaranov/go-openai"
	"github.com/tdrn-org/go-llm"
)

// ProviderNameOpenAI defines the OpenAI provider name (openai).
const ProviderNameOpenAI llm.ProviderName = "openai"

func newModelID(id string) llm.ModelID {
	return llm.ModelID{ProviderName: ProviderNameOpenAI, ID: id}
}

// Provider implements the access to OpenAI compatible LLM services.
type Provider struct {
	client *openai.Client
	logger *slog.Logger
}

// NewProvider creates a new [Provider] for accessing an OpenAI compatible
// LLM services via the given URL and API key.
func NewProvider(baseURL *url.URL, apiKey string) (*Provider, error) {
	logger := slog.With(slog.String("provider", ProviderNameOpenAI.String()), slog.String("baseURL", baseURL.String()))
	logger.Info("creating provider...")
	clientConfig := openai.DefaultConfig(apiKey)
	clientConfig.BaseURL = baseURL.String()
	p := &Provider{
		client: openai.NewClientWithConfig(clientConfig),
		logger: logger,
	}
	return p, nil
}
