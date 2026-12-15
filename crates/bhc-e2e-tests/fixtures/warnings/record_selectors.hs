-- A record field of one constructor of several: its generated selector is
-- partial, but GHC does not warn about it by default.
data Shape = Circle Double | Rect { width :: Double, height :: Double }

main :: IO ()
main = print (width (Rect 2 3) + height (Rect 1 4))
