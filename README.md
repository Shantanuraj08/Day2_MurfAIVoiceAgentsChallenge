# Day 2 – Coffee Shop Barista Agent

For Day 2, your primary objective is to turn the starter agent into a **coffee shop barista** that can take voice orders and show a neat text summary.

### Primary Goal (Required)

- **Persona**: Turn the agent into a friendly barista for a coffee brand of your choice.
- **Order state**: Maintain a small order state object:

```json
{
  "drinkType": "string",
  "size": "string",
  "milk": "string",
  "extras": ["string"],
  "name": "string"
}
```

- **Behavior**:
  - The agent should ask clarifying questions until all fields in the order state are filled.
  - Once the order is complete, save the order to a JSON file summarizing the order.

  **To run refer to READMETORUN.MD**
