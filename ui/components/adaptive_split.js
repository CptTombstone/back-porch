export default {
  template: `
    <div
      ref="root"
      class="bp-adaptive-split"
      :class="{ 'is-split': isSplit, 'split-disabled': !splitEnabled }"
      :data-active-tab="localTab"
      :style="gridVars"
    >
      <div class="bp-adaptive-header ll-col-head">
        <div class="bp-adaptive-header-left">
          <slot name="header_left"></slot>
          <div class="bp-adaptive-tabs" v-show="!isSplit">
            <slot name="header_tabs"></slot>
          </div>
        </div>
        <div class="bp-adaptive-header-right">
          <slot name="header_right"></slot>
        </div>
      </div>

      <slot name="summary"></slot>

      <div class="bp-adaptive-body">
        <div ref="primaryPane" class="bp-adaptive-pane bp-adaptive-primary">
          <div ref="primaryInner" class="bp-adaptive-measure">
            <slot name="primary"></slot>
          </div>
        </div>
        <div
          ref="secondaryPane"
          class="bp-adaptive-pane bp-adaptive-secondary"
          :class="{ 'bp-pulse': pulsing }"
        >
          <div ref="secondaryInner" class="bp-adaptive-measure">
            <slot name="secondary"></slot>
          </div>
        </div>
      </div>
    </div>
  `,
  props: {
    splitEnabled: { type: Boolean, default: true },
    activeTab: { type: String, default: "primary" },
    gapPx: { type: Number, default: 33 },
    breathingPx: { type: Number, default: 96 },
    breathingRatio: { type: Number, default: 0.08 },
    hysteresisPx: { type: Number, default: 24 },
    minPrimaryPx: { type: Number, default: 420 },
    minSecondaryPx: { type: Number, default: 300 },
    maxSecondaryPx: { type: Number, default: 680 },
  },
  data() {
    return {
      isSplit: false,
      localTab: this.splitEnabled && this.activeTab === "secondary" ? "secondary" : "primary",
      measuredPrimaryW: this.minPrimaryPx,
      measuredSecondaryW: this.minSecondaryPx,
      pulsing: false,
    };
  },
  computed: {
    gridVars() {
      return {
        "--bp-primary-min": `${Math.round(this.measuredPrimaryW)}px`,
        "--bp-secondary-min": `${Math.round(this.measuredSecondaryW)}px`,
      };
    },
  },
  watch: {
    activeTab(val) {
      this.localTab = this.splitEnabled && val === "secondary" ? "secondary" : "primary";
    },
    splitEnabled(val) {
      if (!val) {
        this.localTab = "primary";
        this.isSplit = false;
      }
      this.scheduleMeasure();
    },
  },
  mounted() {
    this._rafId = null;
    this._pulseTimer = null;
    this._measuring = false;
    this._rootRo = null;
    this._contentRo = null;
    this._contentMo = null;
    this._xhairNodes = [];
    this._xhairKey = null;
    this._onPointerOver = (e) => this._handleMatrixPointerOver(e);
    this._onPointerLeave = () => this._clearCrosshair();

    if (this.$refs.secondaryInner) {
      this.$refs.secondaryInner.addEventListener("pointerover", this._onPointerOver);
      this.$refs.secondaryInner.addEventListener("pointerleave", this._onPointerLeave);
    }

    if (typeof ResizeObserver !== "undefined") {
      this._rootRo = new ResizeObserver(() => this.scheduleMeasure());
      if (this.$refs.root) this._rootRo.observe(this.$refs.root);

      this._contentRo = new ResizeObserver(() => {
        if (!this._measuring) this.scheduleMeasure();
      });
      if (this.$refs.primaryInner) this._contentRo.observe(this.$refs.primaryInner);
      if (this.$refs.secondaryInner) this._contentRo.observe(this.$refs.secondaryInner);
    }

    if (typeof MutationObserver !== "undefined") {
      this._contentMo = new MutationObserver(() => {
        if (!this._measuring) this.scheduleMeasure();
      });
      const moOpts = { childList: true, subtree: true };
      if (this.$refs.primaryInner) this._contentMo.observe(this.$refs.primaryInner, moOpts);
      if (this.$refs.secondaryInner) this._contentMo.observe(this.$refs.secondaryInner, moOpts);
    }

    this.$nextTick(() => this.scheduleMeasure());
  },
  beforeUnmount() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    if (this._pulseTimer !== null) {
      clearTimeout(this._pulseTimer);
      this._pulseTimer = null;
    }
    if (this._rootRo) {
      this._rootRo.disconnect();
      this._rootRo = null;
    }
    if (this._contentRo) {
      this._contentRo.disconnect();
      this._contentRo = null;
    }
    if (this._contentMo) {
      this._contentMo.disconnect();
      this._contentMo = null;
    }
    if (this.$refs.secondaryInner) {
      this.$refs.secondaryInner.removeEventListener("pointerover", this._onPointerOver);
      this.$refs.secondaryInner.removeEventListener("pointerleave", this._onPointerLeave);
    }
    this._clearCrosshair();
  },
  methods: {
    _clearCrosshair() {
      if (this._xhairNodes && this._xhairNodes.length > 0) {
        for (const el of this._xhairNodes) {
          el.classList.remove("is-xhair", "is-xhair-hdr");
        }
        this._xhairNodes = [];
      }
      this._xhairKey = null;
    },
    _handleMatrixPointerOver(e) {
      const target = e && e.target;
      if (!target || typeof target.closest !== "function") {
        this._clearCrosshair();
        return;
      }
      const table = target.closest(".bp-pairwise-matrix");
      if (!table) {
        this._clearCrosshair();
        return;
      }
      const cell = target.closest("td[data-row-run][data-col-run]");
      if (cell && table.contains(cell)) {
        const r = cell.getAttribute("data-row-run");
        const c = cell.getAttribute("data-col-run");
        const key = `c:${r}:${c}`;
        if (this._xhairKey === key) return;
        this._clearCrosshair();
        this._xhairKey = key;
        const nodes = [];
        table.querySelectorAll(`td[data-row-run="${r}"], td[data-col-run="${c}"]`).forEach((el) => {
          el.classList.add("is-xhair");
          nodes.push(el);
        });
        table.querySelectorAll(`[data-run-label="${r}"], [data-run-label="${c}"]`).forEach((el) => {
          el.classList.add("is-xhair-hdr");
          nodes.push(el);
        });
        this._xhairNodes = nodes;
        return;
      }
      const hdr = target.closest("[data-run-label]");
      if (hdr && table.contains(hdr)) {
        const k = hdr.getAttribute("data-run-label");
        const key = `h:${k}`;
        if (this._xhairKey === key) return;
        this._clearCrosshair();
        this._xhairKey = key;
        const nodes = [];
        table.querySelectorAll(`td[data-row-run="${k}"], td[data-col-run="${k}"]`).forEach((el) => {
          el.classList.add("is-xhair");
          nodes.push(el);
        });
        table.querySelectorAll(`[data-run-label="${k}"]`).forEach((el) => {
          el.classList.add("is-xhair-hdr");
          nodes.push(el);
        });
        this._xhairNodes = nodes;
        return;
      }
      this._clearCrosshair();
    },
    scheduleMeasure() {
      if (this._rafId !== null) return;
      this._rafId = requestAnimationFrame(() => {
        this._rafId = null;
        this.measureNow();
      });
    },
    _measureIntrinsic(containerEl) {
      if (!containerEl) return 0;
      const target =
        containerEl.querySelector("[data-measure-intrinsic]") ||
        containerEl.querySelector("table") ||
        containerEl;

      if (target.tagName === "TABLE") {
        return Math.ceil(Math.max(target.scrollWidth || 0, target.getBoundingClientRect().width || 0));
      }

      // Synchronously probe intrinsic max-content width without triggering a painted frame or feedback loop
      const prevWidth = target.style.width;
      const prevMinWidth = target.style.minWidth;
      let measured = 0;
      try {
        target.style.width = "max-content";
        if (prevMinWidth === "100%") target.style.minWidth = "";
        measured = Math.ceil(Math.max(target.getBoundingClientRect().width || 0, target.scrollWidth || 0));
      } finally {
        target.style.width = prevWidth;
        target.style.minWidth = prevMinWidth;
      }
      return measured;
    },
    measureNow() {
      const root = this.$refs.root;
      if (!root) return;

      const containerW = root.getBoundingClientRect().width || 0;
      if (!this.splitEnabled || containerW <= 0) {
        if (this.isSplit) this.isSplit = false;
        return;
      }

      this._measuring = true;
      let rawPrimaryW = 0;
      let rawSecondaryW = 0;
      try {
        rawPrimaryW = this._measureIntrinsic(this.$refs.primaryInner);
        rawSecondaryW = this._measureIntrinsic(this.$refs.secondaryInner);
      } finally {
        this._measuring = false;
      }

      const primaryW = Math.max(this.minPrimaryPx, rawPrimaryW);
      const secondaryW = Math.min(this.maxSecondaryPx, Math.max(this.minSecondaryPx, rawSecondaryW));

      this.measuredPrimaryW = primaryW;
      this.measuredSecondaryW = secondaryW;

      const contentSum = primaryW + secondaryW;
      const breathing = Math.max(this.breathingPx, Math.round(contentSum * this.breathingRatio));
      const threshold = contentSum + this.gapPx + breathing;

      let nextSplit;
      if (!this.isSplit) {
        nextSplit = containerW >= threshold + this.hysteresisPx;
      } else {
        nextSplit = containerW >= threshold - this.hysteresisPx;
      }

      if (nextSplit !== this.isSplit) {
        this.isSplit = nextSplit;
      }
    },
    remeasure() {
      this.scheduleMeasure();
    },
    pulseSecondary() {
      if (this._pulseTimer !== null) {
        clearTimeout(this._pulseTimer);
        this._pulseTimer = null;
      }
      this.pulsing = false;
      this.$nextTick(() => {
        this.pulsing = true;
        this._pulseTimer = setTimeout(() => {
          this.pulsing = false;
          this._pulseTimer = null;
        }, 680);
      });
    },
  },
};
