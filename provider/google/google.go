//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

// Package google implements access to Google GenAI LLM services.
package google

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/tdrn-org/go-llm"
	"google.golang.org/genai"
)

// ProviderNameGoogle defines the Google GenAI provider name (google).
const ProviderNameGoogle llm.ProviderName = "google"

func newModelID(id string) llm.ModelID {
	return llm.ModelID{ProviderName: ProviderNameGoogle, ID: id}
}

// Provider implements the access to the Google GenAI LLM services.
type Provider struct {
	client *genai.Client
	logger *slog.Logger
}

// NewProvider creates a new [Provider] for accessing the Google GenAI
// LLM services via the given API key.
func NewProvider(ctx context.Context, apiKey string) (*Provider, error) {
	logger := slog.With(slog.String("provider", ProviderNameGoogle.String()))
	logger.Info("creating provider...")
	clientConfig := &genai.ClientConfig{
		APIKey:  apiKey,
		Backend: genai.BackendGeminiAPI,
	}
	client, err := genai.NewClient(ctx, clientConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to create Google GenAI client (cause: %w)", err)
	}
	p := &Provider{
		client: client,
		logger: logger,
	}
	return p, nil
}
