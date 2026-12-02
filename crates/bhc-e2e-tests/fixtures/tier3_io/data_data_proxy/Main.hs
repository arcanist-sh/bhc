-- Proxy through Data.Data and Data.Typeable, which re-export it.
import Data.Data

reproxy :: proxy a -> Proxy b
reproxy _ = Proxy

main :: IO ()
main = do
  print (reproxy (Just True) :: Proxy Int)
  print (Proxy :: Proxy Bool)
