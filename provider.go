//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package llm

import (
	"context"
	"fmt"
	"slices"
	"strings"
)

// ProviderName type for provider names.
type ProviderName string

// See [fmt.Stringer.String]
func (name ProviderName) String() string {
	return string(name)
}

// Provider interface defines the basic LLM provider functions.
type Provider interface {
	// ProviderName gets the provider name of this instance.
	ProviderName() ProviderName
	// ListModels lists the available LLM models.
	ListModels(ctx context.Context) (ModelInfos, error)
	// NewTextEmbedder creates a [TextEmbedder] for the given model and dimension.
	NewTextEmbedder(model string, dimension int) TextEmbedder
}

// ModelID is used to uniquely identify a model by combining the provider name and
// the provider specific model id.
type ModelID struct {
	ProviderName ProviderName
	ID           string
}

// See [fmt.Stringer.String]
func (modelID *ModelID) String() string {
	return fmt.Sprintf("%s:%s", modelID.ProviderName, modelID.ID)
}

// CompareModelIDs compare two model id applying lexical order first to
// the provider name, then to the id.
func CompareModelIDs(a, b ModelID) int {
	comparision := strings.Compare(a.ProviderName.String(), b.ProviderName.String())
	if comparision != 0 {
		return comparision
	}
	return strings.Compare(a.ID, b.ID)
}

// ModelCapability defines a LLM model's capabilities.
type ModelCapability string

const (
	// ModelCapabilityEmbed indicates a model supports embedding.
	ModelCapabilityEmbed ModelCapability = "embed"
	// ModelCapabilityVision indicates a model has vision support.
	ModelCapabilityVision ModelCapability = "vision"
)

// See [fmt.Stringer.String]
func (capability ModelCapability) String() string {
	return string(capability)
}

var allCapabilities []ModelCapability = []ModelCapability{
	ModelCapabilityEmbed,
	ModelCapabilityVision,
}

// ModelCapabilities defines a capability set.
type ModelCapabilities map[ModelCapability]bool

// See [fmt.Stringer.String]
func (capabilities ModelCapabilities) String() string {
	buffer := &strings.Builder{}
	buffer.WriteRune('[')
	for _, capability := range allCapabilities {
		if capabilities.Have(capability) {
			if buffer.Len() > 1 {
				buffer.WriteString(", ")
			} else {
				buffer.WriteRune(' ')
			}
			buffer.WriteString(capability.String())
		}
	}
	buffer.WriteString(" ]")
	return buffer.String()
}

// Set sets the given capability.
func (capabilities *ModelCapabilities) Set(capability ModelCapability) {
	if *capabilities == nil {
		*capabilities = make(ModelCapabilities, 1)
	}
	(*capabilities)[capability] = true
}

// Have checks whether a specific capability is set.
func (capabilities ModelCapabilities) Have(capability ModelCapability) bool {
	if capabilities == nil {
		return false
	}
	return capabilities[capability]
}

// ModelInfo holds information for a specific model.
type ModelInfo struct {
	// ModelID identifies the model this model info refers to.
	ModelID
	// Name contains the name of model.
	Name         string
	Capabilities ModelCapabilities
}

// See [fmt.Stringer.String]
func (model *ModelInfo) String() string {
	return fmt.Sprintf("%s:%s (%s) %s", model.ProviderName, model.ID, model.Name, model.Capabilities)
}

// ModelInfos defines an array of model infos.
type ModelInfos []ModelInfo

// Sort sorts the model infos in place using [CompareModelIDs].
func (models ModelInfos) Sort() {
	slices.SortFunc(models, func(a, b ModelInfo) int {
		return CompareModelIDs(a.ModelID, b.ModelID)
	})
}
