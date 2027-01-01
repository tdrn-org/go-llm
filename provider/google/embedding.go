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
	"github.com/tdrn-org/go-llm/internal/embedding"
	"google.golang.org/genai"
)

var embedPurposeMap map[llm.EmbedPurpose]string = map[llm.EmbedPurpose]string{
	llm.EmbedPurposeRetrievalDocument: "RETRIEVAL_DOCUMENT",
	llm.EmbedPurposeRetrievalQuery:    "RETRIEVAL_QUERY",
}

// See [llm.Provider.NewTextEmbedder]
func (p *Provider) NewTextEmbedder(model string, dimension int) llm.TextEmbedder {
	dimension32 := int32(dimension)
	logger := p.logger.With(slog.String("model", model), slog.Int("dimension", int(dimension32)))
	return &textEmbedder{provider: p, model: model, dimension: dimension32, logger: logger}
}

type textEmbedder struct {
	provider  *Provider
	model     string
	dimension int32
	logger    *slog.Logger
}

// See [llm.TextEmbedder.Provider]
func (te *textEmbedder) Provider() llm.Provider {
	return te.provider
}

// See [llm.TextEmbedder.ModelID]
func (te *textEmbedder) ModelID() llm.ModelID {
	return newModelID(te.model)
}

// See [llm.TextEmbedder.Embed]
func (te *textEmbedder) Embed(ctx context.Context, texts []string, purpose llm.EmbedPurpose, options ...llm.EmbedOption) (*llm.EmbedResponse, error) {
	if len(texts) == 0 {
		te.logger.Info("generating empty text embedding")
		return llm.EmptyEmbedResponse(newModelID(te.model)), nil
	}
	te.logger.Info("generating text embedding(s)...", slog.Int("len", len(texts)))
	contents, config, err := te.newTextEmbedRequest(texts, purpose, options...)
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding config for Google GenAI provider (cause: %w)", err)
	}
	rsp, err := te.provider.client.Models.EmbedContent(ctx, te.model, contents, config)
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via Google GenAI provider (cause: %w)", err)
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

func (te *textEmbedder) newTextEmbedRequest(texts []string, purpose llm.EmbedPurpose, options ...llm.EmbedOption) ([]*genai.Content, *genai.EmbedContentConfig, error) {
	var outputDimensionality *int32
	if te.dimension > 0 {
		outputDimensionality = &te.dimension
	}
	config := &genai.EmbedContentConfig{
		TaskType:             embedPurposeMap[purpose],
		OutputDimensionality: outputDimensionality,
	}
	for _, option := range options {
		err := option.Apply(te, config)
		if err != nil {
			return nil, nil, err
		}
	}
	contents := make([]*genai.Content, 0, len(texts))
	for _, text := range texts {
		contents = append(contents, genai.NewContentFromText(text, genai.RoleUser))
	}
	return contents, config, nil
}

func (te *textEmbedder) newTextEmbedResponse(rsp *genai.EmbedContentResponse) (*llm.EmbedResponse, error) {
	embeddings := make([][]float32, len(rsp.Embeddings))
	for i, item := range rsp.Embeddings {
		if item != nil {
			embeddings[i] = item.Values
		}
	}
	dimension, err := embedding.Dimension(embeddings)
	if err != nil {
		return nil, fmt.Errorf("invalid Google GenAI embedding response: %w", err)
	}
	return &llm.EmbedResponse{Embeddings: embeddings, Dimension: dimension, ModelID: te.ModelID()}, nil
}
