//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package config

import (
	"context"
	"fmt"

	"github.com/tdrn-org/go-config-toml"
	"github.com/tdrn-org/go-llm"
	"github.com/tdrn-org/go-llm/provider/google"
	"github.com/tdrn-org/go-llm/provider/ollama"
	"github.com/tdrn-org/go-llm/provider/openai"
)

// Account configures a single account for a specific LLM provider.
type Account struct {
	// Name used to reference this account.
	Name string `toml:"name"`
	// Provider defines which of the following provider settings to use for this account.
	Provider LLMProvider `toml:"provider"`
	// OllamaServer (Ollama Server) specific provider settings.
	OllamaServer Ollama `toml:"ollama_server"`
	// OllamaCloud (Ollama Cloud) specific  provider settings.
	OllamaCloud Ollama `toml:"ollama_cloud"`
	// Google specific provider settings.
	Google Google `toml:"google"`
	// OpenAI specific provider settings.
	OpenAI OpenAI `toml:"openai"`
}

// NewProvider evaluates the account and creates the corresponding [llm.Provider] instance.
// The result should be cached using a cache key based on the account's name.
func (cfg *Account) NewProvider(ctx context.Context) (llm.Provider, error) {
	var provider llm.Provider
	var err error
	switch cfg.Provider {
	case LLMProvider(ollama.ProviderNameOllamaServer):
		provider, err = ollama.NewServerProvider(cfg.OllamaServer.BaseURL.URL, cfg.OllamaServer.APIKey)
	case LLMProvider(ollama.ProviderNameOllamaCloud):
		provider, err = ollama.NewCloudProvider(cfg.OllamaServer.BaseURL.URL, cfg.OllamaServer.APIKey)
	case LLMProvider(google.ProviderNameGoogle):
		provider, err = google.NewProvider(ctx, cfg.Google.APIKey)
	case LLMProvider(openai.ProviderNameOpenAI):
		provider, err = openai.NewProvider(cfg.OpenAI.BaseURL.URL, cfg.OpenAI.APIKey)
	default:
		err = fmt.Errorf("unexpected LLM provider: %s", cfg.Provider)
	}
	return provider, err
}

// Ollama LLM provider settings.
type Ollama struct {
	// BaseURL defines the URL to use for Ollama access.
	// If not defined, the corresponding default URL for Server or Cloud
	// access is used.
	BaseURL config.URLSpec `toml:"base_url"`
	// APIKey defines the API key to use for Ollama access.
	// An API key is mandatory for the Ollama Cloud access. For Ollama
	// Server access the API key necessity depens on the actual server setup.
	APIKey string `toml:"api_key"`
}

// Google LLM provider settings.
type Google struct {
	// APIKey defines the API key to use for Google access.
	APIKey string `toml:"api_key"`
}

// OpenAI LLM provider settings.
// This configuration can be used for all LLM providers supporting
// an OpenAI compatible API.
type OpenAI struct {
	// BaseURL defines the URL to use for OpenAI access.
	BaseURL config.URLSpec `toml:"base_url"`
	// APIKey defines the API key to use for provider access.
	APIKey string `toml:"api_key"`
}

// LLMProvider defines the known LLM provider types and supports marshaling
// for direct use in config files.
type LLMProvider llm.ProviderName

const (
	// LLMProviderOllamaServer represents a LLM provider backed up by an Ollama server.
	LLMProviderOllamaServer LLMProvider = LLMProvider(ollama.ProviderNameOllamaServer)
	// LLMProviderOllamaCloud represents a LLM provider backed up by Ollama Cloud.
	LLMProviderOllamaCloud LLMProvider = LLMProvider(ollama.ProviderNameOllamaCloud)
	// LLMProviderGoogle represents a LLM provider backed up by the Google platform.
	LLMProviderGoogle LLMProvider = LLMProvider(google.ProviderNameGoogle)
	// LLMProviderOpenAI represents a LLM provider backed up by an OpenAI compatible service.
	LLMProviderOpenAI LLMProvider = LLMProvider(openai.ProviderNameOpenAI)
)

var llmProviderMarshalMap map[LLMProvider]string = map[LLMProvider]string{
	LLMProviderOllamaServer: string(LLMProviderOllamaServer),
	LLMProviderOllamaCloud:  string(LLMProviderOllamaCloud),
	LLMProviderGoogle:       string(LLMProviderGoogle),
	LLMProviderOpenAI:       string(LLMProviderOpenAI),
}

var llmProviderUnmarshalMap map[string]LLMProvider = map[string]LLMProvider{
	string(LLMProviderOllamaServer): LLMProviderOllamaServer,
	string(LLMProviderOllamaCloud):  LLMProviderOllamaCloud,
	string(LLMProviderGoogle):       LLMProviderGoogle,
	string(LLMProviderOpenAI):       LLMProviderOpenAI,
}

func (p LLMProvider) MarshalText() ([]byte, error) {
	return config.MarshalEnum(p, llmProviderMarshalMap)
}

func (p *LLMProvider) UnmarshalText(text []byte) error {
	provider, err := config.UnmarshalEnum(llmProviderUnmarshalMap, text)
	if err != nil {
		return err
	}
	*p = provider
	return nil
}
