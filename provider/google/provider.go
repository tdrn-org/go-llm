//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package google

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/tdrn-org/go-llm"
	"google.golang.org/genai"
)

// See [llm.Provider.ProviderName]
func (p *Provider) ProviderName() llm.ProviderName {
	return ProviderNameGoogle
}

// See [llm.Provider.ListModels]
func (p *Provider) ListModels(ctx context.Context) (llm.ModelInfos, error) {
	p.logger.Info("list models...")
	allModels := p.client.Models.All(ctx)
	models := make(llm.ModelInfos, 0)
	for model, err := range allModels {
		if err != nil {
			return nil, fmt.Errorf("failed to list Google GenAI provider models (cause: %w)", err)
		}
		models = append(models, p.newModelInfo(model))
	}
	models.Sort()
	p.logger.Info("model list received", slog.Int("len", len(models)))
	return models, nil
}

func (p *Provider) newModelInfo(model *genai.Model) llm.ModelInfo {
	name := model.DisplayName
	if name == "" {
		name = model.Name
	}
	var capabilities llm.ModelCapabilities
	for _, supportedAction := range model.SupportedActions {
		switch supportedAction {
		case "embedContent":
			capabilities.Set(llm.ModelCapabilityEmbed)
		}
	}
	return llm.ModelInfo{
		ModelID:      newModelID(model.Name),
		Name:         name,
		Capabilities: capabilities,
	}
}
