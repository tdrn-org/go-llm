//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

// Package ollama implements access to Ollama LLM services (server or cloud based).
package ollama

import (
	"log/slog"
	"net/http"
	"net/url"

	"github.com/ollama/ollama/api"
	"github.com/tdrn-org/go-llm"
)

const (
	// ProviderNameOllamaServer defines the Ollama Server provider name (ollama-server).
	ProviderNameOllamaServer llm.ProviderName = "ollama-server"
	// ProviderNameOllamaCloud defines the Ollama Cloud provider name (ollama-cloud).
	ProviderNameOllamaCloud llm.ProviderName = "ollama-cloud"
)

// DefaultServerURL defines the default base URL for Ollama Server access.
var DefaultServerURL *url.URL = func() *url.URL {
	defaultServerURL, err := url.Parse("http://localhost:11434")
	if err != nil {
		panic(err)
	}
	return defaultServerURL
}()

// DefaultCloudURL defines the default base URL for Ollama Cloud access.
var DefaultCloudURL *url.URL = func() *url.URL {
	defaultCloudURL, err := url.Parse("https://ollama.com")
	if err != nil {
		panic(err)
	}
	return defaultCloudURL
}()

// Provider implements the access to Ollama LLM services.
type Provider struct {
	name   llm.ProviderName
	client *api.Client
	logger *slog.Logger
}

func (p *Provider) newModelID(id string) llm.ModelID {
	return llm.ModelID{ProviderName: p.name, ID: id}
}

// NewServerProvider creates a new [Provider] for accessing Ollama Server based
// LLM services via the given URL and API key. If no URL is given, [DefaultServerURL]
// is used. Whether the API key is required, depends on the server configuration.
func NewServerProvider(baseURL *url.URL, apiKey string) (*Provider, error) {
	return newProvider(ProviderNameOllamaServer, defaultBaseURL(baseURL, DefaultServerURL), apiKey), nil
}

// NewCloudProvider creates a new [Provider] for accessing Ollama Cloud based
// LLM services via the given URL and API key. If no URL is given, [DefaultCloudURL]
// is used.
func NewCloudProvider(baseURL *url.URL, apiKey string) (*Provider, error) {
	if apiKey == "" {
		return nil, llm.ErrMissingAPIKey
	}
	return newProvider(ProviderNameOllamaCloud, defaultBaseURL(baseURL, DefaultCloudURL), apiKey), nil
}

func newProvider(name llm.ProviderName, baseURL *url.URL, apiKey string) *Provider {
	logger := slog.With(slog.String("provider", name.String()), slog.String("baseURL", baseURL.String()))
	logger.Info("creating provider...")
	httpClient := &http.Client{}
	if apiKey != "" {
		httpClient.Transport = &authorizationTransport{
			apiKey: apiKey,
			base:   http.DefaultTransport,
		}
	}
	p := &Provider{
		name:   name,
		client: api.NewClient(baseURL, httpClient),
		logger: logger,
	}
	return p
}

func defaultBaseURL(baseURL, defaultBaseURL *url.URL) *url.URL {
	if baseURL == nil {
		return defaultBaseURL
	}
	return baseURL
}
