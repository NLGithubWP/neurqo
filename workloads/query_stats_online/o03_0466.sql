SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND c.CreationDate<='2011-03-19 05:41:42'::timestamp AND c.Score=0 AND ph.PostHistoryTypeId=1;
