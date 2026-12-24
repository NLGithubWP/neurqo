SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2014-04-06 08:44:36'::timestamp AND ph.PostHistoryTypeId=6;
