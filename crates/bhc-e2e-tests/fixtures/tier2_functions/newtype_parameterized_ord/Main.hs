-- Derived Eq and Ord of parameterized newtypes, whose field mentions the
-- parameter. Expected output from GHC.
newtype WP a = WP (a, Int) deriving (Show, Eq, Ord)
newtype WQ = WQ (Char, Int) deriving (Show, Eq, Ord)
newtype WL a = WL [a] deriving (Show, Eq, Ord)
data DP a = DP (a, Int) deriving (Show, Eq, Ord)
main :: IO ()
main = do
  print (WP ('a', 1) == WP ('a', 1), WP ('a', 1) < WP ('b', 0), compare (WP ('a', 1)) (WP ('a', 1)))
  print (WQ ('a', 1) == WQ ('a', 1), WQ ('a', 1) < WQ ('b', 0))
  print (WL "ab" == WL "ab", WL "ab" < WL "b")
  print (DP ('a', 1) == DP ('a', 1), DP ('a', 1) < DP ('b', 0))
  print (WP ("x", 2) == WP ("x", 2), [WP (Just 'a', 1), WP (Nothing, 2)] < [WP (Just 'a', 1), WP (Just 'b', 0)])
  print (maximum [WP ('a', 3), WP ('c', 1), WP ('b', 9)], WL [WP ('a', 1)] == WL [WP ('a', 1)])
  print (compare (WL [Just 'x']) (WL [Nothing]), WP ('a', 1) /= WP ('a', 2))
