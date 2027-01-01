//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package llm_test

import (
	"fmt"
	"net/url"
	"os"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tdrn-org/go-llm"
	"github.com/tdrn-org/go-llm/provider/google"
	"github.com/tdrn-org/go-llm/provider/ollama"
	"github.com/tdrn-org/go-llm/provider/openai"
)

func TestOllamaServerProvider(t *testing.T) {
	provider := newOllamaServerProvider(t)
	testProvider(t, provider)
}

func TestOllamaCloudProvider(t *testing.T) {
	provider := newOllamaCloudProvider(t)
	testProvider(t, provider)
}

func TestGoogleProvider(t *testing.T) {
	provider := newGoogleProvider(t)
	testProvider(t, provider)
}

func TestOpenAIProvider(t *testing.T) {
	provider := newOpenAIProvider(t)
	testProvider(t, provider)
}

func testProvider(t *testing.T, provider llm.Provider) {
	models, err := provider.ListModels(t.Context())
	require.NoError(t, err)
	for _, model := range models {
		fmt.Println(model.String())
	}
}

func newOllamaServerProvider(t *testing.T) llm.Provider {
	baseURL := ollama.DefaultServerURL
	rawBaseURL := os.Getenv("OLLAMA_SERVER_BASE_URL")
	if rawBaseURL != "" {
		parsedBaseURL, err := url.Parse(rawBaseURL)
		require.NoError(t, err)
		baseURL = parsedBaseURL
	}
	apiKey := os.Getenv("OLLAMA_SERVER_API_KEY")
	if apiKey == "" {
		t.Skip("OLLAMA_SERVER_API_KEY not set; skipping tests")
	}
	provider, err := ollama.NewServerProvider(baseURL, apiKey)
	require.NoError(t, err)
	return provider
}

func newOllamaCloudProvider(t *testing.T) llm.Provider {
	baseURL := ollama.DefaultCloudURL
	rawBaseURL := os.Getenv("OLLAMA_CLOUD_BASE_URL")
	if rawBaseURL != "" {
		parsedBaseURL, err := url.Parse(rawBaseURL)
		require.NoError(t, err)
		baseURL = parsedBaseURL
	}
	apiKey := os.Getenv("OLLAMA_CLOUD_API_KEY")
	if apiKey == "" {
		t.Skip("OLLAMA_CLOUD_API_KEY not set; skipping tests")
	}
	provider, err := ollama.NewCloudProvider(baseURL, apiKey)
	require.NoError(t, err)
	return provider
}

func newGoogleProvider(t *testing.T) llm.Provider {
	apiKey := os.Getenv("GOOGLE_API_KEY")
	if apiKey == "" {
		t.Skip("GOOGLE_API_KEY not set; skipping tests")
	}
	provider, err := google.NewProvider(t.Context(), apiKey)
	require.NoError(t, err)
	return provider
}

func newOpenAIProvider(t *testing.T) llm.Provider {
	rawBaseURL := os.Getenv("OPENAI_BASE_URL")
	if rawBaseURL == "" {
		t.Skip("OPENAI_BASE_URL not set; skipping tests")
	}
	baseURL, err := url.Parse(rawBaseURL)
	require.NoError(t, err)
	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		t.Skip("OPENAI_API_KEY not set; skipping tests")
	}
	provider, err := openai.NewProvider(baseURL, apiKey)
	require.NoError(t, err)
	return provider
}

func TestModelCapabilities(t *testing.T) {
	var capabilities llm.ModelCapabilities
	require.False(t, capabilities.Have(llm.ModelCapabilityEmbed))
	require.False(t, capabilities.Have(llm.ModelCapabilityVision))
	require.Equal(t, "[ ]", capabilities.String())
	capabilities.Set(llm.ModelCapabilityEmbed)
	require.True(t, capabilities.Have(llm.ModelCapabilityEmbed))
	require.False(t, capabilities.Have(llm.ModelCapabilityVision))
	require.Equal(t, "[ embed ]", capabilities.String())
	capabilities.Set(llm.ModelCapabilityVision)
	require.True(t, capabilities.Have(llm.ModelCapabilityVision))
	require.True(t, capabilities.Have(llm.ModelCapabilityVision))
	require.Equal(t, "[ embed, vision ]", capabilities.String())
}
