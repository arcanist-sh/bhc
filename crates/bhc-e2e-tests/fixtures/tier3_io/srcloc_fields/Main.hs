-- GHC.Stack's SrcLoc and its fields (HUnit's failure locations).
import GHC.Stack

f :: Maybe SrcLoc -> String
f Nothing = "none"
f (Just l) = srcLocFile l ++ ":" ++ show (srcLocStartLine l)

main :: IO ()
main = putStrLn (f Nothing) >> putStrLn (f (Just (SrcLoc "p" "M" "M.hs" 3 1 3 9)))
