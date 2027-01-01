import Logo from "../Logo";
import NavItem from "./NavItem";
import { CameraGroupSelector } from "../filter/CameraGroupSelector";
import { Link, useMatch } from "react-router-dom";
import GeneralSettings from "../menu/GeneralSettings";
import AccountSettings from "../menu/AccountSettings";
import useNavigation from "@/hooks/use-navigation";
import { baseUrl } from "@/api/baseUrl";
import { useMemo } from "react";
import { LuPentagon, LuScanSearch } from "react-icons/lu";

// shown to every role, unlike the admin pages
const ZONES_LINK: ReturnType<typeof useNavigation>[number] = {
  id: 100,
  icon: LuPentagon,
  title: "Zones",
  url: "/zones",
};

function Sidebar() {
  const basePath = useMemo(() => new URL(baseUrl).pathname, []);

  const isRootMatch = useMatch("/");
  const isBasePathMatch = useMatch(basePath);

  const navigation = useNavigation();
  // Zones sits after Motion Focus, or last where that is not listed
  const navbarLinks = useMemo(() => {
    const motionFocus = navigation.findIndex(
      (item) => item.url === "/motion-focus",
    );
    const at = motionFocus === -1 ? navigation.length : motionFocus + 1;
    return [...navigation.slice(0, at), ZONES_LINK, ...navigation.slice(at)];
  }, [navigation]);

  return (
    <aside className="scrollbar-container scrollbar-hidden absolute inset-y-0 left-0 z-10 flex w-[52px] flex-col justify-between overflow-y-auto border-r border-secondary-highlight bg-background_alt py-4">
      <span tabIndex={0} className="sr-only" />
      <div className="flex w-full flex-col items-center gap-0">
        <Link to="/">
          <Logo className="mb-6 h-8 w-8" />
        </Link>
        {navbarLinks.map((item) => {
          const showCameraGroups =
            (isRootMatch || isBasePathMatch) && item.id === 1;

          // Explore also holds semantic search, and shows that in its icon
          const Icon = item.url === "/explore" ? LuScanSearch : item.icon;

          return (
            <div key={item.id}>
              <NavItem
                className={`mx-[10px] ${showCameraGroups ? "mb-2" : "mb-4"}`}
                item={item}
                Icon={Icon}
              />
              {showCameraGroups && <CameraGroupSelector className="mb-4" />}
            </div>
          );
        })}
      </div>
      <div className="mb-8 flex flex-col items-center gap-4">
        <GeneralSettings />
        <AccountSettings />
      </div>
    </aside>
  );
}

export default Sidebar;
