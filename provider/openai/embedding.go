//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package openai

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/sashabaranov/go-openai"
	"github.com/tdrn-org/go-llm"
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
	return llm.ModelID{ProviderName: ProviderNameOpenAI, ID: te.model}
}

// See [llm.TextEmbedder.Embed]
func (te *textEmbedder) Embed(ctx context.Context, texts []string, _ llm.EmbedPurpose, options ...llm.EmbedOption) (*llm.EmbedResponse, error) {
	if len(texts) == 0 {
		te.logger.Info("generating empty text embedding")
		return llm.EmptyEmbedResponse(newModelID(te.model)), nil
	}
	te.logger.Info("generating text embedding(s)...", slog.Int("len", len(texts)))
	req, err := te.newTextEmbedRequest(texts, options...)
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding request for OpenAI provider (cause: %w)", err)
	}
	rsp, err := te.provider.client.CreateEmbeddings(ctx, *req)
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via OpenAI provider (cause: %w)", err)
	}
	if len(texts) != len(rsp.Data) {
		return nil, llm.ErrEmbeddingCountMismatch
	}
	response := te.newTextEmbedResponse(&rsp)
	te.logger.Info("text embedding(s) generated", slog.String("responseModel", response.ModelID.ID))
	return response, nil
}

func (te *textEmbedder) newTextEmbedRequest(texts []string, options ...llm.EmbedOption) (*openai.EmbeddingRequest, error) {
	request := &openai.EmbeddingRequest{
		Input:      texts,
		Model:      openai.EmbeddingModel(te.model),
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

func (te *textEmbedder) newTextEmbedResponse(rsp *openai.EmbeddingResponse) *llm.EmbedResponse {
	embeddings := make([][]float32, len(rsp.Data))
	for _, embedding := range rsp.Data {
		embeddings[embedding.Index] = embedding.Embedding
	}
	response := &llm.EmbedResponse{
		Embeddings: embeddings,
		ModelID:    newModelID(string(rsp.Model)),
	}
	return response
}
