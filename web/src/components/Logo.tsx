import { cn } from "@/lib/utils";

const MARK_PATH =
  "M814 321C855 272 906 245 961 245C1016 245 1067 272 1108 321C1065 290 1015 272 961 272C907 272 857 290 814 321ZM789.5 396.5a44 44 0 0 1 88 0V509.5H1045.5V396.5a44 44 0 0 1 88 0V733a44 44 0 0 1-88 0V577H877.5V733a44 44 0 0 1-88 0Z";

type LogoProps = {
  className?: string;
  // draws only the mark in the current text color, for use as a control icon
  markOnly?: boolean;
};
export default function Logo({ className, markOnly = false }: LogoProps) {
  return (
    <svg
      viewBox={markOnly ? "689 239 544 544" : "549 134.5 824 824"}
      className={cn(className)}
    >
      {!markOnly && <circle cx="961" cy="546.5" r="412" fill="#EB4448" />}
      <path d={MARK_PATH} fill={markOnly ? "currentColor" : "#FFFFFF"} />
    </svg>
  );
}
