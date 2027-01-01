//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package ollama

import (
	"context"
	"fmt"
	"log/slog"
	"net/http"

	"github.com/ollama/ollama/api"
	apimodel "github.com/ollama/ollama/types/model"
	"github.com/tdrn-org/go-llm"
)

// See [llm.Provider.ProviderName]
func (p *Provider) ProviderName() llm.ProviderName {
	return p.name
}

// See [llm.Provider.ListModels]
func (p *Provider) ListModels(ctx context.Context) (llm.ModelInfos, error) {
	p.logger.Info("list models...")
	response, err := p.client.List(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list Ollama provider models (cause: %w)", err)
	}
	models := make(llm.ModelInfos, 0, len(response.Models))
	for _, model := range response.Models {
		models = append(models, p.newModelInfo(model))
	}
	models.Sort()
	p.logger.Info("model list received", slog.Int("len", len(models)))
	return models, nil
}

func (p *Provider) newModelInfo(model api.ListModelResponse) llm.ModelInfo {
	var capabilities llm.ModelCapabilities
	for _, capability := range model.Capabilities {
		switch capability {
		case apimodel.CapabilityVision:
			capabilities.Set(llm.ModelCapabilityVision)
		case apimodel.CapabilityEmbedding:
			capabilities.Set(llm.ModelCapabilityEmbed)
		}
	}
	return llm.ModelInfo{
		ModelID:      p.newModelID(model.Model),
		Name:         model.Name,
		Capabilities: capabilities,
	}
}

type authorizationTransport struct {
	apiKey string
	base   http.RoundTripper
}

func (t *authorizationTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(req.Context())
	req.Header.Set("Authorization", "Bearer "+t.apiKey)
	return t.base.RoundTrip(req)
}
