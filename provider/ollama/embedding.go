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

	"github.com/ollama/ollama/api"
	"github.com/tdrn-org/go-llm"
	"github.com/tdrn-org/go-llm/internal/embedding"
)

// See [llm.Provider.NewTextEmbedder]
func (p *Provider) NewTextEmbedder(model string, dimension int) llm.TextEmbedder {
	logger := p.logger.With(slog.String("model", model), slog.Int("dimension", dimension))
	return &textEmbedder{provider: p, model: model, dimension: dimension, logger: logger}
}

type textEmbedder struct {
	provider  *Provider
	model     string
	dimension int
	logger    *slog.Logger
}

// See [llm.TextEmbedder.Provider]
func (te *textEmbedder) Provider() llm.Provider {
	return te.provider
}

// See [llm.TextEmbedder.ModelID]
func (te *textEmbedder) ModelID() llm.ModelID {
	return te.provider.newModelID(te.model)
}

// See [llm.TextEmbedder.Embed]
func (te *textEmbedder) Embed(ctx context.Context, texts []string, _ llm.EmbedPurpose, options ...llm.EmbedOption) (*llm.EmbedResponse, error) {
	if len(texts) == 0 {
		te.logger.Info("generating empty text embedding")
		return llm.EmptyEmbedResponse(te.provider.newModelID(te.model)), nil
	}
	te.logger.Info("generating text embedding(s)...", slog.Int("len", len(texts)))
	req, err := te.newTextEmbedRequest(texts, options...)
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding request for Ollama provider (cause: %w)", err)
	}
	rsp, err := te.provider.client.Embed(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via Ollama provider (cause: %w)", err)
	}
	if len(texts) != len(rsp.Embeddings) {
		return nil, llm.ErrEmbeddingCountMismatch
	}
	response, err := te.newTextEmbedResponse(rsp)
	if err != nil {
		return nil, err
	}
	te.logger.Info("text embedding(s) generated", slog.String("responseModel", response.ModelID.ID))
	return response, nil
}

func (te *textEmbedder) newTextEmbedRequest(texts []string, options ...llm.EmbedOption) (*api.EmbedRequest, error) {
	request := &api.EmbedRequest{
		Model:      te.model,
		Input:      texts,
		Dimensions: te.dimension,
	}
	for _, option := range options {
		err := option.Apply(te, request)
		if err != nil {
			return nil, err
		}
	}
	return request, nil
}

func (te *textEmbedder) newTextEmbedResponse(rsp *api.EmbedResponse) (*llm.EmbedResponse, error) {
	dimension, err := embedding.Dimension(rsp.Embeddings)
	if err != nil {
		return nil, fmt.Errorf("invalid Ollama embedding response: %w", err)
	}
	modelID := te.ModelID()
	if rsp.Model != "" {
		modelID = te.provider.newModelID(rsp.Model)
	}
	return &llm.EmbedResponse{Embeddings: rsp.Embeddings, Dimension: dimension, ModelID: modelID}, nil
}
