use crate::protocol::{ChatMessage, ControlSelection, ControlSpec};
use anyhow::{Context, Result};
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};

pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful assistant.";

pub fn prepare_messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = messages
        .iter()
        .filter(|m| !m.content.trim().is_empty() || m.has_images())
        .cloned()
        .collect();
    let has_system = out.iter().any(|m| m.role == "system");
    if !has_system {
        out.insert(
            0,
            ChatMessage {
                role: "system".to_string(),
                content: DEFAULT_SYSTEM_PROMPT.to_string(),
                images: Vec::new(),
            },
        );
    }
    out
}

/// What the agent does with a control's option values in the prompt, from the
/// control's `localAgent` setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Injection {
    /// Keep the values when the template reads them; otherwise drop them, and an off
    /// option closes an empty reasoning block when the template has one.
    #[default]
    Auto,
    /// Drop the option values and add nothing.
    StripTags,
    /// Drop the option values; an off option closes an empty reasoning block.
    EmptyBlock,
}

impl Injection {
    fn of(control: &ControlSpec) -> Self {
        match control.local_agent.trim().to_ascii_lowercase().as_str() {
            "strip_tags" => Self::StripTags,
            "empty_block" => Self::EmptyBlock,
            _ => Self::Auto,
        }
    }
}

/// The model's serving contract for one request: its controls, the request's choices,
/// and the reasoning markers. Nothing here names a switch; every value comes from the
/// catalog.
/// How the catalog wants short completions to treat thinking switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShortCompletionCutoff {
    /// Force the off option when the completion budget cannot afford reasoning.
    #[default]
    Auto,
    /// Never override the request's choice.
    Never,
    /// Always force the off option when the model has one.
    Always,
}

impl ShortCompletionCutoff {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "never" => Self::Never,
            "always" => Self::Always,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PromptPolicy {
    pub chatml: bool,
    pub controls: Vec<ControlSpec>,
    pub selection: ControlSelection,
    short_completion_cutoff: ShortCompletionCutoff,
    reasoning_open: String,
    reasoning_close: String,
}

impl PromptPolicy {
    pub fn from_catalog(
        chat_template: &str,
        controls: &[ControlSpec],
        selection: &ControlSelection,
        short_completion_cutoff: &str,
    ) -> Self {
        // The first control that names both reasoning markers supplies them.
        let markers = controls.iter().map(|c| &c.response).find(|r| {
            !r.reasoning_open.trim().is_empty() && !r.reasoning_close.trim().is_empty()
        });
        Self {
            chatml: chat_template.trim().eq_ignore_ascii_case("chatml"),
            controls: controls.to_vec(),
            selection: selection.clone(),
            short_completion_cutoff: ShortCompletionCutoff::parse(short_completion_cutoff),
            reasoning_open: markers
                .map(|r| r.reasoning_open.trim().to_string())
                .unwrap_or_default(),
            reasoning_close: markers
                .map(|r| r.reasoning_close.trim().to_string())
                .unwrap_or_default(),
        }
    }

    /// Opening marker of the model's reasoning block. Empty when the model has none.
    pub(crate) fn reasoning_open(&self) -> &str {
        &self.reasoning_open
    }

    fn reasoning_close(&self) -> &str {
        &self.reasoning_close
    }

    fn has_reasoning_block(&self) -> bool {
        !self.reasoning_open.is_empty() && !self.reasoning_close.is_empty()
    }

    /// True when the template writes this model's reasoning block (either marker).
    fn template_has_reasoning_block(&self, template: &str) -> bool {
        (!self.reasoning_open.is_empty() && template.contains(&self.reasoning_open))
            || (!self.reasoning_close.is_empty() && template.contains(&self.reasoning_close))
    }

    /// The option the request chose for a control, or the control's default.
    fn selected_option<'a>(&self, control: &'a ControlSpec) -> Option<&'a crate::protocol::ControlOption> {
        let chosen = self
            .selection
            .get(&control.name)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| control.default_option.trim());
        if chosen.is_empty() {
            return None;
        }
        control.options.iter().find(|o| o.id == chosen)
    }

    /// Puts the option values into the messages as each control's `localAgent` says,
    /// and returns true when the prompt must close an empty reasoning block.
    ///
    /// `template` is the model's chat template when the agent has one. With no
    /// template, `assume_switch` decides whether the values are read: the ChatML path
    /// sets it, since those models read the values in the message text.
    fn apply_controls(
        &self,
        template: Option<&str>,
        assume_switch: bool,
        messages: &mut [ChatMessage],
    ) -> bool {
        let mut close = false;
        for control in &self.controls {
            let values = option_values(control);
            let selected = self.selected_option(control);
            let off = selected.is_some_and(|o| !o.on);
            match Injection::of(control) {
                Injection::StripTags => set_user_tags(messages, &values, None),
                Injection::EmptyBlock => {
                    set_user_tags(messages, &values, None);
                    close |= off && self.has_reasoning_block();
                }
                Injection::Auto => {
                    if reads_control(control, template, assume_switch) {
                        let place = selected
                            .map(|o| o.value.trim())
                            .filter(|v| !v.is_empty());
                        set_user_tags(messages, &values, place);
                    } else {
                        set_user_tags(messages, &values, None);
                        close |= off
                            && template.is_some_and(|t| self.template_has_reasoning_block(t));
                    }
                }
            }
        }
        close
    }

    /// Forces thinking off per the catalog's shortCompletionCutoff. The first control
    /// with an on and an off option takes its off option, but only when its switch can
    /// be expressed (an empty block, a template that reads the value, or a template with
    /// a reasoning block). The request cannot override this when the cutoff fires.
    fn override_short_completion(
        &mut self,
        template: Option<&str>,
        assume_switch: bool,
        max_tokens: u32,
        n_ctx: u32,
    ) {
        match self.short_completion_cutoff {
            ShortCompletionCutoff::Never => return,
            ShortCompletionCutoff::Auto
                if completion_can_afford_reasoning(max_tokens, n_ctx) =>
            {
                return;
            }
            ShortCompletionCutoff::Auto | ShortCompletionCutoff::Always => {}
        }
        for control in &self.controls {
            if !control.options.iter().any(|o| o.on) {
                continue;
            }
            let Some(off) = control
                .options
                .iter()
                .find(|o| !o.on && !o.value.trim().is_empty())
            else {
                continue;
            };
            let known = Injection::of(control) == Injection::EmptyBlock
                || reads_control(control, template, assume_switch)
                || template.is_some_and(|t| self.template_has_reasoning_block(t));
            if known {
                self.selection.insert(control.name.clone(), off.id.clone());
                return;
            }
        }
    }
}

fn option_values(control: &ControlSpec) -> Vec<&str> {
    control
        .options
        .iter()
        .map(|o| o.value.trim())
        .filter(|v| !v.is_empty())
        .collect()
}

/// True when the template reads this control's option values. An on value must appear
/// quoted, since a bare on value also matches inside a reasoning close marker. Other
/// values appear bare. With no template, `assume_switch` answers.
fn reads_control(control: &ControlSpec, template: Option<&str>, assume_switch: bool) -> bool {
    let Some(template) = template else {
        return assume_switch;
    };
    control.options.iter().any(|o| {
        let v = o.value.trim();
        if v.is_empty() {
            return false;
        }
        if o.on {
            template.contains(&format!("'{v}'")) || template.contains(&format!("\"{v}\""))
        } else {
            template.contains(v)
        }
    })
}

pub fn build_chat_prompt(
    model: &LlamaModel,
    messages: &[ChatMessage],
    max_tokens: u32,
    n_ctx: u32,
    model_id: &str,
    policy: &PromptPolicy,
) -> Result<String> {
    let mut prepared = prepare_messages(messages);
    let mut policy = policy.clone();
    // Catalog chatml: skip GGUF jinja. llama.cpp minja often fails on
    // instruct GGUFs that use {% macro %} / tools / tojson. Plaintext
    // "User:" then collapses decode to vocab token 0.
    if policy.chatml {
        policy.override_short_completion(None, true, max_tokens, n_ctx);
        let close = policy.apply_controls(None, true, &mut prepared);
        let prompt = chatml_prompt(&prepared, true);
        return Ok(if close {
            with_empty_think_block(prompt, &policy)
        } else {
            prompt
        });
    }
    let baked = match model.chat_template(None) {
        Ok(tmpl) => tmpl.to_str().ok().map(|s| s.to_string()),
        Err(_) => None,
    };
    if let Some(s) = baked.as_deref() {
        policy.override_short_completion(Some(s), false, max_tokens, n_ctx);
    }
    let close_think = policy.apply_controls(baked.as_deref(), false, &mut prepared);
    let llama_messages: Vec<LlamaChatMessage> = prepared
        .iter()
        .map(|m| {
            let role = normalize_role(&m.role);
            let content = super::vision::content_with_media_markers(m);
            LlamaChatMessage::new(role, content)
        })
        .collect::<Result<_, _>>()
        .context("build llama chat messages")?;

    let prompt = match model.chat_template(None) {
        Ok(tmpl) => match model.apply_chat_template(&tmpl, &llama_messages, true) {
            Ok(prompt) => {
                if baked.as_deref().is_some_and(template_is_chatml) && !prompt_is_chatml(&prompt) {
                    tracing::warn!(
                        model_id,
                        "chat template apply omitted ChatML markers; using ChatML"
                    );
                    chatml_prompt(&prepared, true)
                } else {
                    prompt
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, model_id, "chat template apply failed");
                fallback_prompt(&policy, baked.as_deref(), &prepared)
            }
        },
        Err(_) => fallback_prompt(&policy, baked.as_deref(), &prepared),
    };
    Ok(if close_think {
        with_empty_think_block(prompt, &policy)
    } else {
        prompt
    })
}

/// True when the prompt ends inside an open reasoning block. llama.cpp's Bailing
/// thinking formatter does this. The model's output then starts inside the block
/// and only its closing marker appears. The caller must emit the opening marker too,
/// or the server cannot split the reasoning out and it leaks into the answer.
pub(crate) fn prompt_opens_think_block(prompt: &str, policy: &PromptPolicy) -> bool {
    let open = policy.reasoning_open();
    !open.is_empty() && prompt.trim_end().ends_with(open)
}

/// Ends the prompt with an empty reasoning block so generation starts at the answer.
/// Templates that already open the block in the generation prompt only need closing.
fn with_empty_think_block(prompt: String, policy: &PromptPolicy) -> String {
    if !policy.has_reasoning_block() {
        return prompt;
    }
    let (open, close) = (policy.reasoning_open(), policy.reasoning_close());
    let trimmed = prompt.trim_end();
    if trimmed.ends_with(close) {
        return prompt;
    }
    if trimmed.ends_with(open) {
        return format!("{trimmed}\n\n{close}\n\n");
    }
    format!("{prompt}{open}\n\n{close}\n\n")
}

/// Removes the given option values only as whole words, so text like `/thinker` or
/// `a/think` is left alone.
fn remove_tags(text: &str, tags: &[&str]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let rest = &text[i..];
        let at_word_start = out.is_empty() || out.ends_with(char::is_whitespace);
        let hit = if at_word_start {
            tags.iter()
                .copied()
                .filter(|tag| !tag.is_empty() && rest.starts_with(tag))
                .filter(|tag| {
                    !rest[tag.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
                })
                .max_by_key(|tag| tag.len())
        } else {
            None
        };
        if let Some(tag) = hit {
            i += tag.len();
            continue;
        }
        let ch = rest.chars().next().expect("i < text.len()");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Removes the option values from every user turn. When `place` is set, the last user
/// turn then ends with it. A turn that is only option values becomes the value alone.
/// Other turns keep their text when stripping leaves nothing.
fn set_user_tags(messages: &mut [ChatMessage], values: &[&str], place: Option<&str>) {
    let last_user = messages.iter().rposition(|m| m.role == "user");
    for (i, m) in messages.iter_mut().enumerate() {
        if m.role != "user" {
            continue;
        }
        let stripped = remove_tags(&m.content, values);
        match place {
            Some(tag) if Some(i) == last_user => {
                let base = stripped.trim_end();
                m.content = if base.is_empty() {
                    tag.to_string()
                } else {
                    format!("{base}\n{tag}")
                };
            }
            _ => {
                let kept = stripped.trim();
                if !kept.is_empty() {
                    m.content = kept.to_string();
                }
            }
        }
    }
}

/// True when `max_tokens` can hold chain-of-thought and still emit an answer.
/// Debug 48-token probes stay off. Bracket's default 1024 is enough on 4k/8k
/// windows, but at catalog 32k it is a tiny slice — the model spends the budget
/// inside its reasoning block or collapses to vocab token 0 (`!`).
pub(crate) fn completion_can_afford_reasoning(max_tokens: u32, n_ctx: u32) -> bool {
    max_tokens >= 256 && max_tokens.saturating_mul(8) >= n_ctx.max(1)
}

fn template_is_chatml(template: &str) -> bool {
    template.contains("<|im_start|>") || template.contains("im_start")
}

fn prompt_is_chatml(prompt: &str) -> bool {
    prompt.contains("<|im_start|>")
}

pub(crate) fn chatml_prompt(messages: &[ChatMessage], add_generation: bool) -> String {
    let mut out = String::new();
    for message in messages {
        let role = normalize_role(&message.role);
        out.push_str("<|im_start|>");
        out.push_str(&role);
        out.push('\n');
        out.push_str(&super::vision::content_with_media_markers(message));
        out.push_str("<|im_end|>\n");
    }
    if add_generation {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

fn fallback_prompt(
    policy: &PromptPolicy,
    baked_template: Option<&str>,
    messages: &[ChatMessage],
) -> String {
    if policy.chatml || baked_template.is_some_and(template_is_chatml) {
        chatml_prompt(messages, true)
    } else {
        messages_to_prompt_fallback(messages)
    }
}

/// Trim only: do not strip model-specific reasoning markers.
/// Open R1-class hosts leave `<think>…</think>` in `content` for the client.
pub fn sanitize_completion(_model_id: &str, content: &str) -> String {
    content.trim().to_string()
}

fn normalize_role(role: &str) -> String {
    match role.trim().to_lowercase().as_str() {
        "system" => "system".to_string(),
        "assistant" => "assistant".to_string(),
        _ => "user".to_string(),
    }
}

fn messages_to_prompt_fallback(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for message in messages {
        let role = match message.role.as_str() {
            "system" => "System",
            "assistant" => "Assistant",
            _ => "User",
        };
        out.push_str(&format!(
            "{role}: {}\n",
            super::vision::content_with_media_markers(message)
        ));
    }
    out.push_str("Assistant: ");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{ControlOption, ControlResponse};

    const OPEN: &str = concat!("<", "think", ">");
    const CLOSE: &str = concat!("</", "think", ">");

    fn option(id: &str, value: &str, on: bool) -> ControlOption {
        ControlOption {
            id: id.into(),
            value: value.into(),
            on,
        }
    }

    /// A thinking-style control, written the way the admin would send it.
    fn control(name: &str, local: &str, on: &str, off: &str) -> ControlSpec {
        ControlSpec {
            name: name.into(),
            options: vec![option("on", on, true), option("off", off, false)],
            default_option: String::new(),
            local_agent: local.into(),
            response: ControlResponse {
                reasoning_open: OPEN.into(),
                reasoning_close: CLOSE.into(),
            },
        }
    }

    fn policy(controls: Vec<ControlSpec>, selected: &[(&str, &str)]) -> PromptPolicy {
        policy_with_cutoff(controls, selected, "auto")
    }

    fn policy_with_cutoff(
        controls: Vec<ControlSpec>,
        selected: &[(&str, &str)],
        cutoff: &str,
    ) -> PromptPolicy {
        let selection: ControlSelection = selected
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        PromptPolicy::from_catalog("", &controls, &selection, cutoff)
    }

    fn user(content: &str) -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".into(),
            content: content.into(),
            images: Vec::new(),
        }]
    }

    fn last_user(messages: &[ChatMessage]) -> String {
        messages.last().unwrap().content.clone()
    }

    #[test]
    fn adds_default_system_message() {
        let prepared = prepare_messages(&user("Hi"));
        assert_eq!(prepared[0].role, "system");
        assert_eq!(prepared[1].content, "Hi");
    }

    #[test]
    fn keeps_image_only_user_message() {
        let prepared = prepare_messages(&[ChatMessage {
            role: "user".into(),
            content: String::new(),
            images: vec![crate::protocol::ChatImage {
                mime: "image/png".into(),
                data: "aaaa".into(),
            }],
        }]);
        assert_eq!(prepared[1].role, "user");
    }

    #[test]
    fn passes_through_reasoning_markers() {
        let raw = format!("{OPEN}reason{CLOSE}\nHello there.");
        assert_eq!(
            sanitize_completion("reasoner", &raw),
            format!("{OPEN}reason{CLOSE}\nHello there.")
        );
    }

    #[test]
    fn auto_template_that_reads_the_tag_gets_the_selected_value() {
        let p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "on")]);
        let template = "{% if think %}'/think'{% endif %}";
        let mut msgs = user("hi");
        assert!(!p.apply_controls(Some(template), false, &mut msgs));
        assert_eq!(last_user(&msgs), "hi\n/think");
    }

    #[test]
    fn off_value_is_bare_in_the_template_and_placed_for_off() {
        let p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "off")]);
        let mut msgs = user("hi /think");
        assert!(!p.apply_controls(Some("uses /no_think"), false, &mut msgs));
        assert_eq!(last_user(&msgs), "hi\n/no_think");
    }

    #[test]
    fn tag_only_turn_becomes_the_selected_value() {
        let p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "off")]);
        let mut msgs = user("/think");
        p.apply_controls(Some("uses /no_think"), false, &mut msgs);
        assert_eq!(last_user(&msgs), "/no_think");
    }

    #[test]
    fn template_without_a_switch_strips_and_closes_the_block_when_off() {
        let p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "off")]);
        let mut msgs = user("hi /no_think");
        assert!(p.apply_controls(Some(&format!("writes {OPEN}")), false, &mut msgs));
        assert_eq!(last_user(&msgs), "hi");
    }

    #[test]
    fn template_without_a_switch_or_block_only_strips() {
        let p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "on")]);
        let mut msgs = user("hi /think");
        assert!(!p.apply_controls(Some("plain"), false, &mut msgs));
        assert_eq!(last_user(&msgs), "hi");
    }

    #[test]
    fn on_selection_never_closes_the_block() {
        let p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "on")]);
        let mut msgs = user("hi");
        assert!(!p.apply_controls(Some(&format!("writes {OPEN}")), false, &mut msgs));
    }

    #[test]
    fn strip_tags_drops_values_and_adds_nothing() {
        let p = policy(vec![control("thinking", "strip_tags", "/think", "/no_think")], &[("thinking", "on")]);
        let mut msgs = user("hi /think");
        assert!(!p.apply_controls(Some("'/think'"), false, &mut msgs));
        assert_eq!(last_user(&msgs), "hi");
    }

    #[test]
    fn empty_block_closes_for_off_without_a_template() {
        let p = policy(vec![control("thinking", "empty_block", "/think", "/no_think")], &[("thinking", "off")]);
        let mut msgs = user("hi /no_think");
        assert!(p.apply_controls(None, false, &mut msgs));
        assert_eq!(last_user(&msgs), "hi");
    }

    #[test]
    fn chatml_auto_places_the_selected_value_in_the_text() {
        let p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "off")]);
        let mut msgs = user("hi");
        assert!(!p.apply_controls(None, true, &mut msgs));
        assert_eq!(last_user(&msgs), "hi\n/no_think");
    }

    #[test]
    fn no_template_and_no_assumed_switch_strips_without_placing() {
        let p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "off")]);
        let mut msgs = user("hi /think");
        assert!(!p.apply_controls(None, false, &mut msgs));
        assert_eq!(last_user(&msgs), "hi");
    }

    #[test]
    fn default_option_applies_without_a_selection() {
        let mut c = control("thinking", "auto", "/think", "/no_think");
        c.default_option = "on".into();
        let p = policy(vec![c], &[]);
        let mut msgs = user("hi");
        p.apply_controls(Some("'/think'"), false, &mut msgs);
        assert_eq!(last_user(&msgs), "hi\n/think");
    }

    #[test]
    fn custom_control_uses_its_own_values() {
        let depth = ControlSpec {
            name: "depth".into(),
            options: vec![option("deep", "/deep", true), option("quiet", "/quiet", false)],
            default_option: String::new(),
            local_agent: "auto".into(),
            response: ControlResponse::default(),
        };
        let p = policy(vec![depth], &[("depth", "quiet")]);
        let mut msgs = user("x /deep");
        p.apply_controls(Some("'/deep' or /quiet"), false, &mut msgs);
        assert_eq!(last_user(&msgs), "x\n/quiet");
    }

    #[test]
    fn short_completion_forces_the_off_option() {
        let mut p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "on")]);
        p.override_short_completion(Some("'/think'"), false, 128, 4096);
        assert_eq!(p.selection.get("thinking").map(String::as_str), Some("off"));
    }

    #[test]
    fn short_completion_leaves_unswitched_models_alone() {
        let mut p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "on")]);
        p.override_short_completion(Some("plain"), false, 128, 4096);
        assert_eq!(p.selection.get("thinking").map(String::as_str), Some("on"));
    }

    #[test]
    fn affordable_completion_keeps_the_selection() {
        let mut p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "on")]);
        p.override_short_completion(Some("'/think'"), false, 1024, 4096);
        assert_eq!(p.selection.get("thinking").map(String::as_str), Some("on"));
    }

    #[test]
    fn short_completion_on_chatml_assumes_the_switch() {
        let mut p = policy(vec![control("thinking", "auto", "/think", "/no_think")], &[("thinking", "on")]);
        p.override_short_completion(None, true, 128, 4096);
        assert_eq!(p.selection.get("thinking").map(String::as_str), Some("off"));
    }

    #[test]
    fn short_completion_never_keeps_thinking_on() {
        let mut p = policy_with_cutoff(
            vec![control("thinking", "auto", "/think", "/no_think")],
            &[("thinking", "on")],
            "never",
        );
        p.override_short_completion(Some("'/think'"), false, 128, 4096);
        assert_eq!(p.selection.get("thinking").map(String::as_str), Some("on"));
    }

    #[test]
    fn short_completion_always_forces_off_even_when_affordable() {
        let mut p = policy_with_cutoff(
            vec![control("thinking", "auto", "/think", "/no_think")],
            &[("thinking", "on")],
            "always",
        );
        p.override_short_completion(Some("'/think'"), false, 1024, 4096);
        assert_eq!(p.selection.get("thinking").map(String::as_str), Some("off"));
    }

    #[test]
    fn values_are_removed_only_as_whole_words() {
        assert_eq!(remove_tags("a /thinker and /think", &["/think"]), "a /thinker and ");
        assert_eq!(remove_tags("/no_think now", &["/no_think"]), " now");
    }

    #[test]
    fn empty_block_closes_the_block_after_the_generation_prompt() {
        let p = policy(vec![], &[]);
        let p = PromptPolicy {
            reasoning_open: OPEN.into(),
            reasoning_close: CLOSE.into(),
            ..p
        };
        assert_eq!(
            with_empty_think_block("x<|assistant|>\n".into(), &p),
            format!("x<|assistant|>\n{OPEN}\n\n{CLOSE}\n\n")
        );
        assert_eq!(
            with_empty_think_block(format!("x{OPEN}"), &p),
            format!("x{OPEN}\n\n{CLOSE}\n\n")
        );
    }

    #[test]
    fn prompt_that_opens_the_block_needs_the_open_marker() {
        let p = PromptPolicy {
            reasoning_open: OPEN.into(),
            reasoning_close: CLOSE.into(),
            ..PromptPolicy::default()
        };
        assert!(prompt_opens_think_block(&format!("x{OPEN}"), &p));
        assert!(!prompt_opens_think_block("x", &p));
        // A model with no reasoning markers never has an open block.
        assert!(!prompt_opens_think_block("x", &PromptPolicy::default()));
    }

    #[test]
    fn a_model_without_markers_never_closes_a_block() {
        let mut c = control("thinking", "empty_block", "/think", "/no_think");
        c.response = ControlResponse::default();
        let p = policy(vec![c], &[("thinking", "off")]);
        assert!(!p.has_reasoning_block());
        let mut msgs = user("hi /no_think");
        assert!(!p.apply_controls(Some("anything"), false, &mut msgs));
        assert_eq!(with_empty_think_block("x".into(), &p), "x");
    }

    #[test]
    fn reasoning_markers_come_from_the_first_control_that_has_them() {
        let mut bare = control("a", "auto", "/a_on", "/a_off");
        bare.response = ControlResponse::default();
        let p = policy(vec![bare, control("b", "auto", "/b_on", "/b_off")], &[]);
        assert_eq!(p.reasoning_open(), OPEN);
        assert!(p.has_reasoning_block());
    }

    #[test]
    fn completion_budget_rule() {
        assert!(completion_can_afford_reasoning(1024, 4096));
        assert!(!completion_can_afford_reasoning(48, 4096));
        assert!(!completion_can_afford_reasoning(1024, 32768));
    }
}
