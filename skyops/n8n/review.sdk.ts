import { workflow, node, trigger, expr } from '@n8n/workflow-sdk';
const reviewForm = trigger({ type: 'n8n-nodes-base.formTrigger', version: 2.8, config: { name: 'Expert review form', parameters: {
  formTitle: 'SkyOps expert review',
  formDescription: 'The cloud classifier was unsure about this sky (below its 60% trust threshold). Look at the frame in the SkyOps station tab and choose the cloud type you see.',
  formFields: { values: [
    { fieldType: 'hiddenField', fieldName: 'frame_id' },
    { fieldType: 'hiddenField', fieldName: 'model_guess' },
    { fieldLabel: 'Cloud type you see', fieldName: 'cloud_type', fieldType: 'dropdown', fieldOptions: { values: [{ option: "Clear sky" }, { option: "Cumulonimbus/Nimbostratus" }, { option: "Cumulus" }, { option: "Stratocumulus/Altostratus" }, { option: "Stratus" }, { option: "Cirrostratus/Cirrus" }, { option: "Altocumulus/Cirrocumulus" }] }, requiredField: true },
    { fieldLabel: 'How sure are you?', fieldName: 'expert_confidence', fieldType: 'dropdown', fieldOptions: { values: [{ option: 'certain' }, { option: 'fairly sure' }, { option: 'guessing' }] } }
  ] },
  responseMode: 'lastNode',
  options: { path: 'skyops-review', appendAttribution: false }
} } });
const sendLabel = node({ type: 'n8n-nodes-base.form', version: 2.6, config: { name: 'Send label to SkyOps station', parameters: {
  operation: 'completion', respondWith: 'redirect',
  redirectUrl: expr('http://localhost:8766/label?id={{ encodeURIComponent($json.frame_id) }}&label={{ encodeURIComponent($json.cloud_type) }}&model_guess={{ encodeURIComponent($json.model_guess) }}&sure={{ encodeURIComponent($json.expert_confidence) }}')
} } });
export default workflow('skyops-expert-review', 'SkyOps expert review (human in the loop)')
  .add(reviewForm)
  .to(sendLabel);